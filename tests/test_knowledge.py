"""Knowledge base: markdown chunks stored in an in-memory ChromaDB collection."""
import re

import numpy as np
import pytest
from chromadb import EmbeddingFunction

from app.composer.genres import GENRES
from app.knowledge import Chunk, KnowledgeBase, LsaEmbedding, load_chunks

# The questions procedural.plan_procedural asks, as f"{genre} {topic}"
PLANNER_TOPICS = ["song structure", "chord progression", "arrangement", "drum groove",
                  "automation", "melody motif"]
LEGACY_SOURCES = {"loudness.md", "stereo-dynamics.md", "tone.md", "workflow.md"}


@pytest.fixture(scope="module")
def kb():
    return KnowledgeBase()


def test_loads_all_chunks(kb):
    assert len(kb.chunks) >= 60 and len({c.id for c in kb.chunks}) == len(kb.chunks)


def test_has_forty_new_chunks_with_tags(kb):
    new = [c for c in kb.chunks if c.source not in LEGACY_SOURCES]
    assert len(new) >= 40
    assert all(c.tags and c.text for c in kb.chunks)


def test_every_genre_has_specific_chunks(kb):
    for genre in GENRES:
        assert len([c for c in kb.chunks if genre in c.genres]) >= 5, genre


def test_genres_line_is_parsed(tmp_path):
    (tmp_path / "a.md").write_text(
        "## One\ntags: x, y\ngenres: house, dnb\nbody one\n\n## Two\ntags: z\nbody two\n",
        encoding="utf-8")
    one, two = load_chunks(tmp_path)
    assert one.genres == ("house", "dnb") and one.tags == ("x", "y") and one.text == "body one"
    assert two.genres == () and two.text == "body two"


def test_genre_filter(kb):
    hits = kb.search("chord progression", k=5, genre="synthwave")
    assert hits and all(not c.genres or "synthwave" in c.genres for c, _ in hits)


def test_unknown_genre_only_returns_generic_chunks(kb):
    hits = kb.search("chord progression", k=5, genre="polka")
    assert hits and all(not c.genres for c, _ in hits)


def test_finds_sidechain(kb):
    assert any("sidechain" in c.tags for c, _ in kb.search("kick ducking the bass", k=3))


def test_search_returns_k_scored_chunks_best_first(kb):
    hits = kb.search("reverb tail too long", k=4)
    assert len(hits) == 4 and all(isinstance(c, Chunk) for c, _ in hits)
    scores = [s for _, s in hits]
    assert scores == sorted(scores, reverse=True)


def test_k_larger_than_the_collection_is_clamped(kb):
    assert len(kb.search("bass", k=10_000)) == len(kb.chunks)


def test_get_by_id(kb):
    chunk = kb.chunks[3]
    assert kb.get(chunk.id) is chunk and kb.get("no-such-chunk") is None


@pytest.mark.parametrize("genre", list(GENRES))
@pytest.mark.parametrize("topic", PLANNER_TOPICS)
def test_planner_topics_find_a_genre_chunk(kb, genre, topic):
    chunk, score = kb.search(f"{genre} {topic}", k=1, genre=genre)[0]
    assert genre in chunk.genres, (chunk.id, chunk.genres)
    assert score > 0.2


def test_paraphrase_muddy_low_end(kb):
    hits = kb.search("the low end is muddy", k=3)
    assert any("mud" in c.tags or "muddy" in c.tags or "low mids" in c.tags for c, _ in hits)


def test_paraphrase_drop_hits_harder(kb):
    hits = kb.search("make the drop hit harder", k=3)
    assert any({"sidechain", "drop", "kick"} & set(c.tags) for c, _ in hits)


def test_default_embedder_is_light_and_normalised(kb):
    embedder = kb.embedding_function
    assert isinstance(embedder, LsaEmbedding)
    vectors = np.array(embedder(["warm pad with a slow attack", "808 sub boom"]))
    assert vectors.shape[1] <= 128
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)


def test_tiny_knowledge_base_fits_the_embedder():
    chunks = [Chunk("a", "Kick", ("kick",), (), "punchy kick drum", "t.md"),
              Chunk("b", "Pad", ("pad",), (), "slow warm pad chords", "t.md")]
    hits = KnowledgeBase(chunks).search("kick drum", k=1)
    assert hits[0][0].id == "a"


def test_custom_embedding_function_is_used():
    class WordCount(EmbeddingFunction):
        def __init__(self):
            self.calls = 0

        @staticmethod
        def name():
            return "word-count"

        def get_config(self):
            return {}

        @staticmethod
        def build_from_config(config):
            return WordCount()

        def __call__(self, input):  # pylint: disable=redefined-builtin
            self.calls += 1
            vocab = ["kick", "pad"]
            out = []
            for text in input:
                v = np.array([text.lower().count(w) for w in vocab], dtype=np.float32) + 0.01
                out.append(v / np.linalg.norm(v))
            return out

    chunks = [Chunk("a", "Kick", ("kick",), (), "kick kick", "t.md"),
              Chunk("b", "Pad", ("pad",), (), "pad pad", "t.md")]
    fake = WordCount()
    base = KnowledgeBase(chunks, embedding_function=fake)
    assert base.search("pad", k=1)[0][0].id == "b" and fake.calls >= 2


def test_two_knowledge_bases_do_not_share_chunks():
    one = KnowledgeBase([Chunk("a", "Kick", ("kick",), (), "kick drum", "t.md"),
                         Chunk("b", "Pad", ("pad",), (), "warm pad", "t.md")])
    two = KnowledgeBase([Chunk("c", "Bell", ("bell",), (), "glassy bell", "t.md"),
                         Chunk("d", "Lead", ("lead",), (), "saw lead", "t.md")])
    assert {c.id for c, _ in one.search("drum", k=5)} == {"a", "b"}
    assert {c.id for c, _ in two.search("drum", k=5)} == {"c", "d"}


def test_empty_knowledge_base_is_an_error():
    with pytest.raises(ValueError):
        KnowledgeBase([])


def test_chunk_ids_are_slugs(kb):
    assert all(re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", c.id) for c in kb.chunks)
