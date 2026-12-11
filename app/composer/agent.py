"""Claude as producer: reads the inputs into brief parts and plans the song with tools.

Optional path, used only when the visitor pastes an Anthropic API key. Claude writes no
notes: it returns a SongPlan that expand_plan develops. Any failure raises LLMError, and
the caller falls back to the procedural planner.

The key lives only on the producer instance (and the SDK client built from it). It never
appears in logs, error messages or repr(): every SDK error becomes an LLMError with a
short generic category, raised outside the `except` block so no original exception (whose
text may echo the request) stays attached.
"""

import base64
import io
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

from app.composer.brief import BriefPart, SongBrief
from app.composer.genres import GENRES
from app.composer.procedural import target_bars
from app.composer.score import ROLES, SONG_PLAN_SCHEMA, SongPlan, validate_plan
from app.dsp.preset_names import PRESET_NAMES

log = logging.getLogger(__name__)

DEFAULT_MODEL = "claude-opus-5-5"
MAX_TURNS = 6  # requests per produce(); the last one must answer without tools
REQUEST_TIMEOUT_S = 60.0  # per request, also capped by what is left of the deadline
PRODUCE_DEADLINE_S = 150.0  # whole produce() call, every request and retry included
INTERPRET_DEADLINE_S = 45.0
PRODUCE_MAX_TOKENS = 12000  # adaptive thinking + a 2-4k token plan
INTERPRET_MAX_TOKENS = 4000
SEARCH_RESULTS = 4
SEARCH_FLOOR = 0.05  # KnowledgeBase.search always returns k hits, even unrelated ones
SNIPPET_CHARS = 600
MAX_IMAGE_SIDE = 1024
MAX_IMAGE_PIXELS = 40_000_000
MAX_MOOD_CHARS = 40
_BETAS = ["server-side-fallback-2026-07-01"]
_EPHEMERAL = {"type": "ephemeral"}
_IMAGE_TYPES = {"PNG": "image/png", "JPEG": "image/jpeg", "WEBP": "image/webp"}


class LLMError(RuntimeError):
    """Claude could not produce a usable answer; the message is short and holds no secrets."""


# --- prompts and schemas ------------------------------------------------------------------

PRODUCER_SYSTEM = f"""You are the producer of a short instrumental track. You make the \
decisions; code writes every note from your plan.

You decide:
- Form: sections in order, each with a name, bars and energy (0-1). Code stretches the form \
to the requested duration on a 4-bar grid and appends a short held-tonic ending, so do not \
write an ending section. Use the genre template's section names (intro, drop, break, verse, \
chorus...): drum patterns are chosen by section name, and a repeated name repeats its material.
- Harmony: one roman numeral per bar, relative to the brief's key. Upper case is major, \
lower case minor; allowed suffixes are 7, maj7, 9, sus2, sus4 and dim. Chords cycle when a \
section has more bars than chords.
- Sounds: tracks with an id, a role ({", ".join(ROLES)}), a preset, pan (-1 to 1) and \
gain_db (0 for the main parts, negative for supporting ones). Each section lists the ids of \
the tracks that play in it; build energy by adding and removing tracks.
- Motif: an optional one- or two-bar hook as [start_beat, duration_beats, midi_pitch] in \
the key, pitches 60-84, for the lead. If the brief already has a motif (the listener's own \
melody), return an empty motif so code uses theirs.
- Automations: ramps of cutoff, gain or reverb_send (0-1) on one track over one section, \
such as a filter opening through a build or reverb swelling in a break.
- Reasons: four to seven short sentences, each explaining one decision and citing in \
sources the ids of the knowledge fragments that support it (an empty list if none does).

Keep the brief's genre, key, tempo and mood, and follow the listener's wishes (instruments, \
notes) over genre habits.

Tools: call get_genre_template first. Then call search_knowledge one to three times for \
the decisions you want to ground (song structure, chord progression, sound design, \
arrangement, automation). The knowledge base is in English: always write queries in \
English, even when the brief or the listener's words are in Spanish. Call \
get_input_analysis when the brief's provenance mentions melody, reference or image. Cite \
only ids that search_knowledge returned. You have at most {MAX_TURNS - 1} rounds of tool \
calls; then answer with the plan as JSON."""

INTERPRET_SYSTEM = f"""You turn a listener's request for an instrumental track into brief \
fields. The request may be in Spanish or English; answer in English.

Return two objects. "text" holds only what the written request asks for; "image" holds \
only what the picture suggests (all null and an empty list when there is no picture). Use \
null for anything the input does not suggest; never guess to fill a field.

Fields:
- genre: one of {", ".join(sorted(GENRES))}.
- bpm: a tempo the listener wrote.
- key: a full key like "F# minor" or "Bb major", only when one is named; otherwise key_mode \
("major" or "minor") when only the mood implies one.
- mood: one lower-case English word (e.g. mellow, nostalgic, dark, euphoric, dreamy, sad).
- energy and brightness: 0 to 1.
- instruments: presets that match instruments the input asks for, from: \
{", ".join(PRESET_NAMES)}."""


def _nullable(schema: dict[str, Any]) -> dict[str, Any]:
    return {"anyOf": [schema, {"type": "null"}]}


_PART_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "genre": _nullable({"type": "string", "enum": sorted(GENRES)}),
        "bpm": _nullable({"type": "number"}),
        "key": _nullable({"type": "string"}),
        "key_mode": _nullable({"type": "string", "enum": ["major", "minor"]}),
        "mood": _nullable({"type": "string"}),
        "energy": _nullable({"type": "number", "description": "0 to 1."}),
        "brightness": _nullable({"type": "number", "description": "0 to 1."}),
        "instruments": {"type": "array", "items": {"type": "string", "enum": list(PRESET_NAMES)}},
    },
    "additionalProperties": False,
}
_PART_SCHEMA["required"] = list(_PART_SCHEMA["properties"])
INTERPRET_SCHEMA: dict[str, Any] = {
    "type": "object", "properties": {"text": _PART_SCHEMA, "image": _PART_SCHEMA},
    "required": ["text", "image"], "additionalProperties": False}

_GENRE_ARG = {"type": "string", "enum": sorted(GENRES)}
TOOLS: list[dict[str, Any]] = [
    {"name": "get_genre_template",
     "description": "The genre's template: tempo range, idiomatic progressions for major and "
                    "minor keys, typical forms, default tracks with presets, section names "
                    "that have their own drum pattern, swing and moods.",
     "strict": True,
     "input_schema": {"type": "object", "properties": {"genre": _GENRE_ARG},
                      "required": ["genre"], "additionalProperties": False}},
    {"name": "search_knowledge",
     "description": "Search the production knowledge base (English only) for fragments about "
                    "composition, arrangement, sound design and mixing, filtered to the genre. "
                    f"Returns up to {SEARCH_RESULTS} fragments with id, title, text and score; "
                    "cite the ids in reasons.",
     "strict": True,
     "input_schema": {"type": "object",
                      "properties": {"query": {"type": "string",
                                               "description": "An English search query."},
                                     "genre": _GENRE_ARG},
                      "required": ["query", "genre"], "additionalProperties": False}},
    {"name": "get_input_analysis",
     "description": "What code measured in the listener's inputs: hummed melody, reference "
                    "track and image features, when they were given.",
     "strict": True,
     "input_schema": {"type": "object", "properties": {}, "required": [],
                      "additionalProperties": False}},
]


# --- helpers ------------------------------------------------------------------------------

def _compact(value: Any) -> str:
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False, default=str)


def _low_credit(exc: Any) -> bool:
    """Whether the API error body says the account is out of credit (the body has no key)."""
    body = getattr(exc, "body", None)
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return False
    return (error.get("type") == "billing_error"
            or "credit balance" in str(error.get("message", "")).lower())


def _error_category(sdk: Any, exc: Exception) -> str:
    """A short, secret-free name for an SDK error (most specific class first)."""
    if isinstance(exc, sdk.APIStatusError) and _low_credit(exc):
        return "credit balance"
    for cls, name in ((sdk.AuthenticationError, "authentication"),
                      (sdk.PermissionDeniedError, "permission"),
                      (sdk.RateLimitError, "rate limit"),
                      (sdk.OverloadedError, "overloaded"),
                      (sdk.BadRequestError, "bad request"),
                      (sdk.NotFoundError, "not found"),
                      (sdk.APITimeoutError, "timeout"),
                      (sdk.APIConnectionError, "connection")):
        if isinstance(exc, cls):
            return name
    if isinstance(exc, sdk.APIStatusError):
        return "server error" if exc.status_code >= 500 else f"HTTP {exc.status_code}"
    return "client error"


def _image_block(path: Path) -> dict[str, Any]:
    """The image as a base64 block: PNG, JPEG or WebP (others become PNG), long side <= 1024.

    The size is checked from the header, before any pixel is decoded."""
    try:
        with Image.open(path) as img:
            if img.size[0] * img.size[1] > MAX_IMAGE_PIXELS:
                raise LLMError("image too large")
            fmt = img.format if img.format in _IMAGE_TYPES else "PNG"
            if fmt == "JPEG":  # decode at a reduced scale straight away
                img.draft(None, (MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            img.load()
            picture = img if fmt != "PNG" or img.mode in ("RGB", "RGBA", "L", "LA", "P") \
                else img.convert("RGBA")
            picture.thumbnail((MAX_IMAGE_SIDE, MAX_IMAGE_SIDE))
            buffer = io.BytesIO()
            picture.save(buffer, fmt)
    except Image.DecompressionBombError:
        raise LLMError("image too large") from None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("The file is not a readable image.") from exc
    return {"type": "image", "source": {
        "type": "base64", "media_type": _IMAGE_TYPES[fmt],
        "data": base64.standard_b64encode(buffer.getvalue()).decode("ascii")}}


def _clean_part(raw: Any) -> dict[str, Any]:
    """Keep the fields BriefPart understands; unknown genres and presets are dropped."""
    if not isinstance(raw, dict):
        return {}
    fields = {name: value for name, value in raw.items()
              if name in _PART_SCHEMA["properties"] and value not in (None, "", [])}
    if fields.get("genre") not in GENRES:
        fields.pop("genre", None)
    instruments = [i for i in fields.pop("instruments", []) or [] if i in PRESET_NAMES]
    if instruments:
        fields["instruments"] = instruments
    if "key" in fields:
        fields.pop("key_mode", None)
    if "mood" in fields:
        fields["mood"] = str(fields["mood"])[:MAX_MOOD_CHARS]
    return fields


def _genre_template(genre_id: str) -> dict[str, Any]:
    genre = GENRES[genre_id]
    other = "major" if genre.mode_bias == "minor" else "minor"
    return {
        "genre": genre.id, "name": genre.name, "bpm_range": list(genre.bpm_range),
        "mode_bias": genre.mode_bias,
        "progressions": {genre.mode_bias: genre.progressions, other: genre.alt_progressions},
        "forms": [[[name, bars] for name, bars in form] for form in genre.forms],
        "default_tracks": [{"id": t.id, "role": t.role, "preset": t.preset, "pan": t.pan,
                            "gain_db": t.gain_db} for t in genre.default_tracks],
        "drum_pattern_sections": sorted(genre.drum_patterns),
        "swing": genre.swing, "moods": list(genre.moods),
    }


def _text(response: Any) -> str:
    return "".join(b.text for b in response.content if getattr(b, "type", None) == "text")


def _check_stop(response: Any) -> None:
    if response.stop_reason == "refusal":
        raise LLMError("Claude request failed: refusal")
    if response.stop_reason == "max_tokens":
        raise LLMError("Claude request failed: max_tokens")


def _parse_json(response: Any) -> Any:
    try:
        return json.loads(_text(response))
    except json.JSONDecodeError:
        raise LLMError("Claude request failed: schema mismatch") from None


# --- the producer -------------------------------------------------------------------------

class ClaudeProducer:
    """Claude reading the inputs (interpret) and planning the song with tools (produce)."""

    def __init__(self, api_key: str, model: str | None = None, client: Any = None,
                 clock: Any = time.monotonic):
        self._api_key = api_key
        self.model = model or os.environ.get("COPILOT_MODEL", DEFAULT_MODEL)
        self._client = client
        self._clock = clock

    def __repr__(self) -> str:
        return f"ClaudeProducer(model={self.model!r})"

    # -- transport --

    def _get_client(self) -> Any:
        if self._client is None:
            import anthropic  # pylint: disable=import-outside-toplevel  # keeps startup light
            self._client = anthropic.Anthropic(api_key=self._api_key,
                                               timeout=REQUEST_TIMEOUT_S, max_retries=1)
        return self._client

    def _send(self, params: dict[str, Any], deadline: float) -> Any:
        """One streamed request that must finish by `deadline` (on self._clock).

        The HTTP timeout is what is left of the deadline (at most REQUEST_TIMEOUT_S), with one
        retry only if it fits; every streamed event checks the clock, and a request still
        streaming at the deadline is closed. SDK errors become a generic LLMError with no
        cause attached."""
        import anthropic  # pylint: disable=import-outside-toplevel
        category = "timeout"
        remaining = deadline - self._clock()
        if remaining > 0:
            timeout = min(REQUEST_TIMEOUT_S, remaining)
            client = self._get_client().with_options(
                timeout=timeout, max_retries=1 if 2 * timeout <= remaining else 0)
            try:
                with client.beta.messages.stream(
                        model=self.model, betas=_BETAS, fallbacks="default", **params) as stream:
                    for _event in stream:
                        if self._clock() >= deadline:
                            break  # leaving the block closes the stream
                    else:
                        return stream.get_final_message()
            except anthropic.AnthropicError as exc:
                category = _error_category(anthropic, exc)
        # Raised here, outside `except`, so the SDK exception is neither cause nor context.
        log.warning("Claude request failed: %s", category)
        raise LLMError(f"Claude request failed: {category}")

    # -- interpret --

    def interpret(self, text: str, image_path: Path | None,
                  deadline_s: float = INTERPRET_DEADLINE_S) -> list[BriefPart]:
        """Read the request text and the image in one call; one BriefPart per input given."""
        deadline = self._clock() + deadline_s
        has_text = bool(text and text.strip())
        if not has_text and image_path is None:
            return []
        content: list[dict[str, Any]] = []
        if image_path is not None:
            content.append(_image_block(Path(image_path)))
        request = (f"<request>\n{text.strip()}\n</request>" if has_text
                   else "There is no written request.")
        picture = "The picture is attached." if image_path is not None else "There is no picture."
        content.append({"type": "text", "text": f"{request}\n{picture}"})
        response = self._send({
            "max_tokens": INTERPRET_MAX_TOKENS, "system": INTERPRET_SYSTEM,
            "messages": [{"role": "user", "content": content}],
            "output_config": {"effort": "low",
                              "format": {"type": "json_schema", "schema": INTERPRET_SCHEMA}}},
            deadline)
        _check_stop(response)
        data = _parse_json(response)
        if not isinstance(data, dict):
            raise LLMError("Claude request failed: schema mismatch")
        parts = []
        if has_text:
            parts.append(BriefPart(_clean_part(data.get("text")), "text"))
        if image_path is not None:
            parts.append(BriefPart(_clean_part(data.get("image")), "image"))
        return parts

    # -- produce --

    def produce(self, brief: SongBrief, kb: Any, analysis: dict,
                deadline_s: float = PRODUCE_DEADLINE_S) -> SongPlan:
        """Plan the song in a tool-use loop of at most MAX_TURNS requests and deadline_s s."""
        deadline = self._clock() + deadline_s
        retrieved: set[str] = set()

        def run_tool(name: str, args: dict[str, Any]) -> tuple[str, bool]:
            genre = args.get("genre")
            if name == "get_input_analysis":
                return _compact(analysis or {}), False
            if name not in ("get_genre_template", "search_knowledge"):
                return f"Unknown tool {str(name)[:40]!r}.", True
            if genre not in GENRES:
                return f"Unknown genre {str(genre)[:40]!r}; use one of {sorted(GENRES)}.", True
            if name == "get_genre_template":
                return _compact(_genre_template(genre)), False
            if name == "search_knowledge" and isinstance(args.get("query"), str):
                hits = [{"id": chunk.id, "title": chunk.title, "text": chunk.text[:SNIPPET_CHARS],
                         "score": round(score, 3)}
                        for chunk, score in kb.search(args["query"], k=SEARCH_RESULTS,
                                                      genre=genre)
                        if score >= SEARCH_FLOOR]
                retrieved.update(h["id"] for h in hits)
                return _compact(hits), False
            return "search_knowledge needs a text query.", True

        bars = target_bars(brief.duration_s, brief.bpm)
        messages: list[dict[str, Any]] = [{"role": "user", "content": (
            f"<brief>\n{_compact(brief.to_dict())}\n</brief>\n"
            f"Plan about {bars} bars ({brief.duration_s} s at {brief.bpm:g} BPM).")}]
        system = [{"type": "text", "text": PRODUCER_SYSTEM, "cache_control": _EPHEMERAL}]
        output_config = {"effort": "medium",
                         "format": {"type": "json_schema", "schema": SONG_PLAN_SCHEMA}}

        for turn in range(MAX_TURNS):
            params: dict[str, Any] = {
                "max_tokens": PRODUCE_MAX_TOKENS, "system": system, "tools": TOOLS,
                "messages": messages, "output_config": output_config,
                "cache_control": _EPHEMERAL}  # caches the growing conversation tail
            if turn == MAX_TURNS - 1:
                params["tool_choice"] = {"type": "none"}
            response = self._send(params, deadline)
            _check_stop(response)
            calls = [b for b in response.content if getattr(b, "type", None) == "tool_use"]
            if response.stop_reason != "tool_use" or not calls:
                return self._finish(response, brief, retrieved)
            if turn == MAX_TURNS - 1:
                break
            messages.append({"role": "assistant", "content": response.content})
            results: list[dict[str, Any]] = []
            for call in calls:
                output, failed = run_tool(call.name, call.input if isinstance(call.input, dict)
                                          else {})
                result = {"type": "tool_result", "tool_use_id": call.id, "content": output}
                if failed:
                    result["is_error"] = True
                results.append(result)
            if turn == MAX_TURNS - 2:
                results.append({"type": "text", "text": "Tool budget used up: answer now with "
                                                        "the final plan as JSON."})
            messages.append({"role": "user", "content": results})
        log.warning("Claude request failed: turn limit")
        raise LLMError("Claude request failed: turn limit")

    @staticmethod
    def _finish(response: Any, brief: SongBrief, retrieved: set[str]) -> SongPlan:
        data = _parse_json(response)
        try:
            plan = SongPlan.from_dict(data)
        except (KeyError, TypeError, ValueError, AttributeError):
            plan = None
        if plan is None or not plan.sections or not plan.tracks:
            raise LLMError("Claude request failed: schema mismatch")
        for reason in plan.reasons:
            reason.sources = [s for s in reason.sources if s in retrieved]
        fixed, fixes = validate_plan(plan, brief)
        if fixes:
            log.info("Claude plan corrected: %d fix(es)", len(fixes))
        return fixed
