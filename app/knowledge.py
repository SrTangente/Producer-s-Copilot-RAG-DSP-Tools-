"""Production knowledge base: markdown chunks in an in-memory ChromaDB collection.

Chroma is the vector store; the embedding is a light in-process LSA (TF-IDF over 1-2-grams
followed by a truncated SVD), fitted on the chunks themselves. It needs no model download
and fits a 512 MB instance, unlike Chroma's default ONNX embedding.
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb
import numpy as np
from chromadb import EmbeddingFunction

KNOWLEDGE_DIR = Path(__file__).parent / "knowledge"
LSA_DIMENSIONS = 128


@dataclass(frozen=True)
class Chunk:
    id: str
    title: str
    tags: tuple[str, ...]
    genres: tuple[str, ...]  # empty: applies to every genre
    text: str
    source: str

    def as_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "tags": list(self.tags),
                "genres": list(self.genres), "text": self.text, "source": self.source}


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")


def _csv(line: str) -> tuple[str, ...]:
    return tuple(t.strip() for t in line.split(",") if t.strip())


def load_chunks(directory: Path = KNOWLEDGE_DIR) -> list[Chunk]:
    """Each `## Heading` section of each markdown file (subfolders included) is one chunk.
    Optional `tags:` and `genres:` lines right after the heading add retrieval keywords and
    restrict the chunk to those genres."""
    chunks = []
    for path in sorted(directory.rglob("*.md")):
        for section in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
            title, _, body = section.partition("\n")
            body = body.strip()
            fields: dict[str, tuple[str, ...]] = {}
            while True:
                match = re.match(r"(tags|genres):(.*)(?:\n|$)", body)
                if not match:
                    break
                fields[match.group(1)] = _csv(match.group(2))
                body = body[match.end():].strip()
            chunks.append(Chunk(id=_slug(title.strip()), title=title.strip(),
                                tags=fields.get("tags", ()), genres=fields.get("genres", ()),
                                text=body, source=path.relative_to(directory).as_posix()))
    return chunks


def _document(chunk: Chunk) -> str:
    # Title and tags are repeated so they weigh more than body text
    return f"{chunk.title} {chunk.title} {' '.join(chunk.tags)} {' '.join(chunk.tags)} {chunk.text}"


class LsaEmbedding(EmbeddingFunction):
    """Chroma embedding function: TF-IDF (1-2-grams) + truncated SVD, L2-normalised.

    Fitted once on the corpus it will index; queries are projected into the same space.
    """

    def __init__(self, documents: list[str] | None = None, dimensions: int = LSA_DIMENSIONS):
        # Imported here so the server starts quickly on a small instance
        from sklearn.decomposition import TruncatedSVD  # pylint: disable=import-outside-toplevel
        from sklearn.feature_extraction.text import TfidfVectorizer  # pylint: disable=import-outside-toplevel

        self.dimensions = dimensions
        self._vectorizer = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True,
                                           stop_words="english")
        self._svd: Any = None
        if documents:
            matrix = self._vectorizer.fit_transform(documents)
            rank = max(1, min(dimensions, matrix.shape[0] - 1, matrix.shape[1] - 1))
            self.dimensions = rank
            self._svd = TruncatedSVD(n_components=rank, algorithm="arpack", random_state=0)
            self._svd.fit(matrix)

    @staticmethod
    def name() -> str:
        return "lsa-tfidf-svd"

    def get_config(self) -> dict[str, Any]:
        return {"dimensions": self.dimensions}

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LsaEmbedding":
        return LsaEmbedding(dimensions=config.get("dimensions", LSA_DIMENSIONS))

    def default_space(self) -> str:
        return "cosine"

    def __call__(self, input: list[str]) -> list[np.ndarray]:  # pylint: disable=redefined-builtin
        if self._svd is None:
            raise RuntimeError("LsaEmbedding has not been fitted on any documents")
        vectors = self._svd.transform(self._vectorizer.transform(input))
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        vectors = vectors / np.where(norms > 0, norms, 1.0)
        return [row.astype(np.float32) for row in vectors]


class KnowledgeBase:
    """Genre metadata: Chroma cannot store lists, so each chunk carries one boolean flag per
    genre (`genre_<id>`), plus `generic` when it has no genres. A genre search keeps chunks
    that have the genre's flag or are generic."""

    def __init__(self, chunks: list[Chunk] | None = None, embedding_function: Any = None):
        self.chunks = chunks if chunks is not None else load_chunks()
        if not self.chunks:
            raise ValueError("Knowledge base is empty")
        self._by_id = {c.id: c for c in self.chunks}
        docs = [_document(c) for c in self.chunks]
        self.embedding_function = embedding_function or LsaEmbedding(docs)
        # The in-memory client is process-wide: a unique name keeps instances apart
        self._collection = chromadb.EphemeralClient().create_collection(
            f"knowledge-{uuid.uuid4().hex}", embedding_function=self.embedding_function,
            configuration={"hnsw": {"space": "cosine"}})
        self._collection.add(
            ids=[c.id for c in self.chunks], documents=docs,
            metadatas=[{"generic": not c.genres, **{f"genre_{g}": True for g in c.genres}}
                       for c in self.chunks])

    def get(self, chunk_id: str) -> Chunk | None:
        return self._by_id.get(chunk_id)

    def search(self, query: str, k: int = 3, genre: str | None = None) -> list[tuple[Chunk, float]]:
        """Top `k` chunks by cosine similarity (best first); with `genre`, only chunks for that
        genre or for every genre.

        Always returns `k` hits (fewer only if the collection or the filter has fewer), even
        when the best score is near 0, so callers must apply their own score floor. The corpus
        and the embedder are English-only: pass English queries."""
        where = None
        if genre:
            where = {"$or": [{f"genre_{genre}": True}, {"generic": True}]}
        found = self._collection.query(query_texts=[query], n_results=min(k, len(self.chunks)),
                                       where=where)
        return [(self._by_id[i], 1.0 - float(d))
                for i, d in zip(found["ids"][0], found["distances"][0])]

    def retrieve_for(self, queries: list[str], per_query: int = 2, limit: int = 8) -> list[Chunk]:
        """Union of the top results for several queries, best first, de-duplicated."""
        best: dict[str, float] = {}
        for query in queries:
            for chunk, score in self.search(query, k=per_query):
                if score >= 0.05:
                    best[chunk.id] = max(best.get(chunk.id, 0.0), score)
        ranked = sorted(best, key=best.get, reverse=True)[:limit]
        return [self._by_id[i] for i in ranked]
