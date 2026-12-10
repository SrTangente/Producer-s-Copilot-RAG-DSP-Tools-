"""ClaudeProducer with fake clients: tool loop, citations, errors, image input. No network."""

import base64
import io
import json
import logging
from types import SimpleNamespace

import anthropic
import httpx2
import pytest
from PIL import Image

from app.composer import agent
from app.composer.agent import ClaudeProducer, LLMError
from app.composer.brief import BriefPart, merge_parts
from app.composer.genres import GENRES
from app.composer.procedural import expand_plan
from app.composer.score import SONG_PLAN_SCHEMA, validate_plan, validate_score
from app.dsp.preset_names import PRESET_NAMES
from app.knowledge import KnowledgeBase

KEY = "sk-ant-secret-123"


# --- fake Anthropic client ---------------------------------------------------------------

def text_block(text):
    return SimpleNamespace(type="text", text=text)


def tool_use(name, tool_input, block_id):
    return SimpleNamespace(type="tool_use", id=block_id, name=name, input=tool_input)


def response(*blocks, stop_reason="end_turn"):
    return SimpleNamespace(content=list(blocks), stop_reason=stop_reason)


class FakeStream:
    """Context manager like the SDK's MessageStream: raises on enter or returns a message."""

    def __init__(self, outcome):
        self.outcome = outcome

    def __enter__(self):
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return self.outcome


class FakeClient:
    """Stands in for anthropic.Anthropic: `beta.messages.stream(**params)` replays a script.

    Each script step is a response, an exception to raise, or a callable taking the request
    params and returning one of those. The last step repeats once the script runs out.
    """

    def __init__(self, *script):
        self.script = list(script)
        self.requests = []
        self.tool_names = {}  # tool_use id -> tool name, for every call the fake made
        self.beta = SimpleNamespace(messages=SimpleNamespace(stream=self._stream))

    def _stream(self, **params):
        self.requests.append({**params, "messages": list(params["messages"])})
        step = self.script[min(len(self.requests), len(self.script)) - 1]
        outcome = step(params) if callable(step) else step
        if not isinstance(outcome, BaseException):
            self.tool_names.update({b.id: b.name for b in outcome.content
                                    if b.type == "tool_use"})
        return FakeStream(outcome)

    def tool_results(self):
        """(tool_use_id, result block) for every tool result sent back, in order."""
        found = []
        for request in self.requests:
            last = request["messages"][-1]
            if last["role"] == "user" and isinstance(last["content"], list):
                found += [(b["tool_use_id"], b) for b in last["content"]
                          if isinstance(b, dict) and b.get("type") == "tool_result"]
        return list(dict(found).items())

    @property
    def tools_called(self):
        """Names of the tool calls the producer answered, in order."""
        return [self.tool_names[tid] for tid, _ in self.tool_results()]

    @property
    def retrieved_ids(self):
        """Every knowledge id search_knowledge returned in this conversation."""
        return {hit["id"] for tid, block in self.tool_results()
                if self.tool_names[tid] == "search_knowledge"
                for hit in json.loads(block["content"])}


def _search_ids(params):
    """Ids in the search_knowledge results of the latest request."""
    ids = []
    for block in params["messages"][-1]["content"]:
        if isinstance(block, dict) and block.get("tool_use_id", "").startswith("search"):
            ids += [hit["id"] for hit in json.loads(block["content"])]
    return ids


def house_plan(sources):
    """A valid A minor house plan with the genre's default tracks."""
    tracks = GENRES["house"].default_tracks
    ids = [t.id for t in tracks]
    return {
        "sections": [
            {"name": "intro", "bars": 8, "energy": 0.3, "chords": ["i", "VI", "III", "VII"],
             "tracks": ["kick", "hat_closed", "pad"]},
            {"name": "drop", "bars": 16, "energy": 1.0, "chords": ["i", "VI", "III", "VII"],
             "tracks": ids},
            {"name": "break", "bars": 8, "energy": 0.4, "chords": ["VI", "VII", "i", "i"],
             "tracks": ["pad", "lead"]},
            {"name": "drop", "bars": 16, "energy": 1.0, "chords": ["i", "VI", "III", "VII"],
             "tracks": ids},
            {"name": "outro", "bars": 8, "energy": 0.3, "chords": ["i", "VI", "III", "VII"],
             "tracks": ["kick", "hat_closed", "pad"]},
        ],
        "tracks": [{"id": t.id, "role": t.role, "preset": t.preset, "pan": t.pan,
                    "gain_db": t.gain_db} for t in tracks],
        "motif": [[0, 1, 69], [1, 0.5, 72], [1.5, 0.5, 71], [2, 2, 69]],
        "automations": [{"track": "pad", "param": "cutoff", "section": "intro",
                         "start": 0.2, "end": 0.8}],
        "reasons": [{"decision": "Classic intro-drop-break-drop form.", "sources": sources}],
    }


def scripted_session(extra_sources=()):
    """Template, then a search, then a plan citing the first search hit (plus extras)."""
    return FakeClient(
        response(tool_use("get_genre_template", {"genre": "house"}, "template-1"),
                 stop_reason="tool_use"),
        response(text_block("Looking up arrangement advice."),
                 tool_use("search_knowledge", {"query": "house arrangement build drop",
                                               "genre": "house"}, "search-1"),
                 stop_reason="tool_use"),
        lambda params: response(text_block(json.dumps(
            house_plan(_search_ids(params)[:1] + list(extra_sources))))),
    )


def sdk_error(cls, message):
    request = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
    if cls is anthropic.APITimeoutError:
        return cls(request=request)
    if cls is anthropic.APIConnectionError:
        return cls(message=message, request=request)
    status = {anthropic.AuthenticationError: 401, anthropic.PermissionDeniedError: 403,
              anthropic.RateLimitError: 429, anthropic.OverloadedError: 529,
              anthropic.BadRequestError: 400, anthropic.InternalServerError: 500}[cls]
    return cls(message, response=httpx2.Response(status, request=request),
               body={"error": {"message": message}})


# --- fixtures ----------------------------------------------------------------------------

@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


@pytest.fixture
def brief():
    return merge_parts([BriefPart({"genre": "house", "key": "A minor", "bpm": 124}, "text")],
                       90, 1)


@pytest.fixture
def fake_client_with_tool_calls():
    return scripted_session()


@pytest.fixture
def fake_client_citing_unknown_id():
    return scripted_session(extra_sources=["made-up-source", "mixing-and-loudness"])


@pytest.fixture
def looping_client():
    counter = iter(range(100))
    return FakeClient(lambda params: response(
        tool_use("search_knowledge", {"query": "house drums", "genre": "house"},
                 f"search-{next(counter)}"), stop_reason="tool_use"))


# --- produce -----------------------------------------------------------------------------

def test_produce_uses_tools_and_returns_valid_plan(fake_client_with_tool_calls, kb, brief):
    plan = ClaudeProducer("sk-test", client=fake_client_with_tool_calls).produce(brief, kb, {})
    assert fake_client_with_tool_calls.tools_called == ["get_genre_template", "search_knowledge"]
    assert validate_plan(plan, brief)[1] == []
    assert [s.name for s in plan.sections] == ["intro", "drop", "break", "drop", "outro"]
    assert plan.reasons[0].sources  # the retrieved id survives


def test_reasons_cite_only_retrieved_sources(fake_client_citing_unknown_id, kb, brief):
    plan = ClaudeProducer("sk-test", client=fake_client_citing_unknown_id).produce(brief, kb, {})
    cited = [s for r in plan.reasons for s in r.sources]
    assert cited
    assert all(s in fake_client_citing_unknown_id.retrieved_ids for r in plan.reasons
               for s in r.sources)
    assert "made-up-source" not in cited
    # a real knowledge id that search_knowledge did not return is dropped too
    assert "mixing-and-loudness" not in cited


def test_request_shape(fake_client_with_tool_calls, kb, brief, monkeypatch):
    monkeypatch.delenv("COPILOT_MODEL", raising=False)
    ClaudeProducer("sk-test", client=fake_client_with_tool_calls).produce(brief, kb, {})
    first = fake_client_with_tool_calls.requests[0]
    assert first["model"] == "claude-opus-5-5"
    assert first["output_config"]["format"] == {"type": "json_schema",
                                                "schema": SONG_PLAN_SCHEMA}
    assert first["betas"] == ["server-side-fallback-2026-07-01"]
    assert first["fallbacks"] == "default"
    assert 2000 <= first["max_tokens"] <= 16000
    assert sorted(t["name"] for t in first["tools"]) == [
        "get_genre_template", "get_input_analysis", "search_knowledge"]
    assert all(t["strict"] for t in first["tools"])
    assert first["system"][-1]["cache_control"] == {"type": "ephemeral"}
    assert first["cache_control"] == {"type": "ephemeral"}
    assert "English" in first["system"][0]["text"]
    assert "house" in first["messages"][0]["content"]
    assert first.get("tool_choice", {"type": "auto"}) == {"type": "auto"}
    # the system prompt and tools are byte-identical on every turn (prompt cache)
    for later in fake_client_with_tool_calls.requests[1:]:
        assert later["system"] == first["system"] and later["tools"] == first["tools"]


def test_model_from_env(fake_client_with_tool_calls, kb, brief, monkeypatch):
    monkeypatch.setenv("COPILOT_MODEL", "claude-sonnet-5-5")
    ClaudeProducer("sk-test", client=fake_client_with_tool_calls).produce(brief, kb, {})
    assert fake_client_with_tool_calls.requests[0]["model"] == "claude-sonnet-5-5"
    producer = ClaudeProducer("sk-test", model="claude-opus-5", client=FakeClient())
    assert producer.model == "claude-opus-5"


def test_tool_results_are_compact(kb, brief):
    analysis = {"melody": {"notes": 12}, "reference": None}
    client = FakeClient(
        response(tool_use("get_genre_template", {"genre": "house"}, "template-1"),
                 tool_use("search_knowledge", {"query": "chord progression minor house",
                                               "genre": "house"}, "search-1"),
                 tool_use("get_input_analysis", {}, "analysis-1"),
                 tool_use("get_genre_template", {"genre": "polka"}, "template-2"),
                 stop_reason="tool_use"),
        lambda params: response(text_block(json.dumps(house_plan([])))))
    ClaudeProducer("sk-test", client=client).produce(brief, kb, analysis)
    results = dict(client.tool_results())
    assert len(client.requests[1]["messages"][-1]["content"]) == 4  # one message, all results

    template = json.loads(results["template-1"]["content"])
    assert template["progressions"]["minor"] == GENRES["house"].progressions
    assert [t["preset"] for t in template["default_tracks"]] == [
        t.preset for t in GENRES["house"].default_tracks]
    assert ", " not in results["template-1"]["content"]  # compact separators

    hits = json.loads(results["search-1"]["content"])
    assert hits and all(set(h) == {"id", "title", "text", "score"} for h in hits)
    assert all(len(h["text"]) <= 600 and h["score"] >= 0.05 for h in hits)
    assert all(kb.get(h["id"]) for h in hits)

    assert json.loads(results["analysis-1"]["content"]) == analysis
    assert results["template-2"]["is_error"] is True


def test_search_drops_weak_hits(kb, brief):
    strong, weak = kb.chunks[0], kb.chunks[1]
    searches = []

    def search(query, k, genre):
        searches.append((query, k, genre))
        return [(strong, 0.31), (weak, 0.049)]

    client = FakeClient(
        response(tool_use("search_knowledge", {"query": "drop arrangement", "genre": "house"},
                          "search-1"), stop_reason="tool_use"),
        lambda params: response(text_block(json.dumps(house_plan([weak.id, strong.id])))))
    plan = ClaudeProducer("sk-test", client=client).produce(
        brief, SimpleNamespace(search=search), {})
    hits = json.loads(dict(client.tool_results())["search-1"]["content"])
    assert [h["id"] for h in hits] == [strong.id]
    assert searches == [("drop arrangement", agent.SEARCH_RESULTS, "house")]
    assert plan.reasons[0].sources == [strong.id]  # the weak hit was never retrieved


def test_turn_limit(looping_client, kb, brief):
    with pytest.raises(LLMError, match="turn limit"):
        ClaudeProducer("sk-test", client=looping_client).produce(brief, kb, {})
    assert len(looping_client.requests) == 6
    # the last turn tells Claude to answer without tools
    assert looping_client.requests[-1]["tool_choice"] == {"type": "none"}
    assert all(r.get("tool_choice", {"type": "auto"}) == {"type": "auto"}
               for r in looping_client.requests[:-1])


@pytest.mark.parametrize("stop_reason, message", [("refusal", "refusal"),
                                                  ("max_tokens", "max_tokens")])
def test_refusal_and_cut_off_raise(stop_reason, message, kb, brief):
    client = FakeClient(response(text_block('{"sections": ['), stop_reason=stop_reason))
    with pytest.raises(LLMError, match=message):
        ClaudeProducer("sk-test", client=client).produce(brief, kb, {})


@pytest.mark.parametrize("payload", ["not json", json.dumps({"sections": [{"name": "a"}]}),
                                     json.dumps({**house_plan([]), "sections": []})])
def test_schema_mismatch_raises(payload, kb, brief):
    client = FakeClient(response(text_block(payload)))
    with pytest.raises(LLMError, match="schema mismatch"):
        ClaudeProducer("sk-test", client=client).produce(brief, kb, {})


def test_plan_is_validated(kb, brief):
    plan = house_plan([])
    plan["sections"][0]["chords"] = ["Xmaj13"]
    plan["tracks"][0]["preset"] = "kazoo"
    client = FakeClient(response(text_block(json.dumps(plan))))
    fixed = ClaudeProducer("sk-test", client=client).produce(brief, kb, {})
    assert fixed.sections[0].chords != ["Xmaj13"]
    assert fixed.tracks[0].preset in PRESET_NAMES


def test_produce_end_to_end_expands_to_a_clean_score(fake_client_with_tool_calls, kb, brief):
    plan = ClaudeProducer("sk-test", client=fake_client_with_tool_calls).produce(brief, kb, {})
    score = expand_plan(plan, brief)
    assert score.total_beats > 0
    assert any(t.notes for t in score.tracks)
    assert validate_score(score)[1] == []


# --- errors ------------------------------------------------------------------------------

ERRORS = [(anthropic.AuthenticationError, "authentication"),
          (anthropic.PermissionDeniedError, "permission"),
          (anthropic.RateLimitError, "rate limit"),
          (anthropic.OverloadedError, "overloaded"),
          (anthropic.BadRequestError, "bad request"),
          (anthropic.InternalServerError, "server error"),
          (anthropic.APITimeoutError, "timeout"),
          (anthropic.APIConnectionError, "connection")]


@pytest.mark.parametrize("cls, category", ERRORS)
def test_errors_never_leak_key(cls, category, brief, kb, caplog):  # Review Focus 3
    caplog.set_level(logging.DEBUG)
    producer = ClaudeProducer(KEY, client=FakeClient(sdk_error(cls, "bad key " + KEY)))
    with pytest.raises(LLMError) as exc:
        producer.produce(brief, kb, {})
    assert str(exc.value) == f"Claude request failed: {category}"
    for text in (str(exc.value), repr(exc.value), repr(producer), caplog.text):
        assert KEY not in text
    assert exc.value.__cause__ is None and exc.value.__context__ is None


def test_interpret_errors_never_leak_key(caplog):
    caplog.set_level(logging.DEBUG)
    producer = ClaudeProducer(KEY, client=FakeClient(
        sdk_error(anthropic.AuthenticationError, "invalid x-api-key " + KEY)))
    with pytest.raises(LLMError, match="authentication") as exc:
        producer.interpret("lofi triste", None)
    assert KEY not in str(exc.value) + repr(exc.value) + caplog.text + repr(producer)


def test_client_is_built_lazily_with_the_key(monkeypatch, brief, kb):
    built = []

    def fake_anthropic(**kwargs):
        built.append(kwargs)
        return FakeClient(response(text_block(json.dumps(house_plan([])))))

    monkeypatch.setattr(anthropic, "Anthropic", fake_anthropic)
    producer = ClaudeProducer(KEY)
    assert built == []
    producer.produce(brief, kb, {})
    producer.produce(brief, kb, {})
    assert len(built) == 1
    assert built[0]["api_key"] == KEY and built[0]["max_retries"] == 1
    assert 0 < built[0]["timeout"] <= 120
    assert KEY not in repr(producer)


# --- interpret ---------------------------------------------------------------------------

def interpretation(text_fields=None, image_fields=None):
    empty = {"genre": None, "bpm": None, "key": None, "key_mode": None, "mood": None,
             "energy": None, "brightness": None, "instruments": []}
    return response(text_block(json.dumps({"text": {**empty, **(text_fields or {})},
                                           "image": {**empty, **(image_fields or {})}})))


def test_interpret_text_only():
    client = FakeClient(interpretation({"genre": "lofi", "mood": "sad", "key_mode": "minor",
                                        "energy": 0.3, "instruments": ["fm_epiano", "banjo"]}))
    parts = ClaudeProducer("sk-test", client=client).interpret("un lofi triste con piano", None)
    assert [p.source for p in parts] == ["text"]
    assert parts[0].fields == {"genre": "lofi", "mood": "sad", "key_mode": "minor",
                               "energy": 0.3, "instruments": ["fm_epiano"]}
    request = client.requests[0]
    assert request["output_config"]["format"]["type"] == "json_schema"
    content = request["messages"][0]["content"]
    assert not any(b.get("type") == "image" for b in content)
    assert any("un lofi triste con piano" in b.get("text", "") for b in content)


def test_interpret_drops_unknown_values_and_prefers_key_over_mode():
    client = FakeClient(interpretation({"genre": "polka", "key": "F# minor",
                                        "key_mode": "minor", "bpm": 92}))
    [part] = ClaudeProducer("sk-test", client=client).interpret("polka in F# minor, 92 bpm",
                                                                None)
    assert part.fields == {"key": "F# minor", "bpm": 92}


def test_interpret_text_and_image_returns_two_parts(tmp_path):
    path = tmp_path / "big.png"
    Image.new("RGB", (2400, 1200), (20, 30, 120)).save(path)
    client = FakeClient(interpretation({"genre": "synthwave"},
                                       {"mood": "dreamy", "brightness": 0.2,
                                        "key_mode": "minor", "genre": "ambient"}))
    parts = ClaudeProducer("sk-test", client=client).interpret("synthwave", path)
    assert [p.source for p in parts] == ["text", "image"]
    assert parts[1].fields == {"mood": "dreamy", "brightness": 0.2, "key_mode": "minor",
                               "genre": "ambient"}
    # merge_parts gives the text priority over the image
    assert merge_parts(parts, 90, 1).genre == "synthwave"

    [image] = [b for b in client.requests[0]["messages"][0]["content"] if b["type"] == "image"]
    assert image["source"]["type"] == "base64"
    assert image["source"]["media_type"] == "image/png"
    with Image.open(io.BytesIO(base64.b64decode(image["source"]["data"]))) as sent:
        assert max(sent.size) == 1024 and sent.size == (1024, 512)


@pytest.mark.parametrize("fmt, media_type", [("JPEG", "image/jpeg"), ("WEBP", "image/webp"),
                                             ("BMP", "image/png")])
def test_interpret_image_formats(tmp_path, fmt, media_type):
    path = tmp_path / f"pic.{fmt.lower()}"
    Image.new("RGB", (300, 200), (200, 120, 40)).save(path, fmt)
    client = FakeClient(interpretation(image_fields={"mood": "sunny"}))
    parts = ClaudeProducer("sk-test", client=client).interpret("", path)
    assert [p.source for p in parts] == ["image"]
    [image] = [b for b in client.requests[0]["messages"][0]["content"] if b["type"] == "image"]
    assert image["source"]["media_type"] == media_type
    with Image.open(io.BytesIO(base64.b64decode(image["source"]["data"]))) as sent:
        assert sent.size == (300, 200)


def test_interpret_unreadable_image(tmp_path):
    path = tmp_path / "not-an-image.png"
    path.write_bytes(b"hello")
    with pytest.raises(ValueError):
        ClaudeProducer("sk-test", client=FakeClient()).interpret("", path)


def test_interpret_nothing_to_read_makes_no_call():
    client = FakeClient()
    assert ClaudeProducer("sk-test", client=client).interpret("   ", None) == []
    assert client.requests == []


def test_interpret_refusal_raises():
    client = FakeClient(response(stop_reason="refusal"))
    with pytest.raises(LLMError, match="refusal"):
        ClaudeProducer("sk-test", client=client).interpret("lofi", None)


def test_module_exports():
    assert agent.MAX_TURNS == 6
    assert issubclass(LLMError, RuntimeError)
