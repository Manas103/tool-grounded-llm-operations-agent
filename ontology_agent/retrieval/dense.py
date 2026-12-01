"""Dense retrieval with a small sentence-transformers model, on CPU.

Two small, general-purpose English models, each pinned to a fixed revision
so a rerun downloads the same weights (`DENSE_MODELS`):

- `sentence-transformers/all-MiniLM-L6-v2`: 22M parameters, 384 dimensions;
- `BAAI/bge-small-en-v1.5`: 33M parameters, 384 dimensions, trained for
  retrieval with an instruction prefix on queries (not on passages).

Passages and queries are embedded with L2 normalization and scored by dot
product (cosine similarity). No paid API and no GPU is involved.

`sentence_transformers` is imported lazily so the rest of the package, and
the BM25 path, run without torch installed (`requirements.txt` vs
`requirements-embed.txt`). Passage embeddings can be cached to disk, keyed
by model, revision and a hash of the passage texts.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

from ontology_agent.retrieval.types import Hit, Passage

DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

# name -> (hub id, pinned revision, query prefix)
DENSE_MODELS = {
    "all-MiniLM-L6-v2": (DEFAULT_MODEL, DEFAULT_REVISION, ""),
    "bge-small-en-v1.5": (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "Represent this sentence for searching relevant passages: ",
    ),
}


class DenseRetriever:
    def __init__(
        self,
        passages: list[Passage],
        model_name: str = DEFAULT_MODEL,
        revision: str | None = DEFAULT_REVISION,
        cache_dir: str | None = None,
        batch_size: int = 64,
        query_prefix: str = "",
    ):
        from sentence_transformers import SentenceTransformer  # lazy: needs torch

        self.passages = passages
        self.model_name = model_name
        self.name = "dense:" + model_name.split("/")[-1]
        self.model = SentenceTransformer(model_name, revision=revision, device="cpu")
        self.batch_size = batch_size
        self.query_prefix = query_prefix
        self.matrix = self._passage_embeddings(cache_dir, revision)
        self.types = np.array([p.object_type for p in passages])

    def _embed(self, texts: list[str]) -> np.ndarray:
        vectors = self.model.encode(
            texts, batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=False,
        )
        return vectors.astype(np.float32)

    def _passage_embeddings(self, cache_dir: str | None, revision: str | None) -> np.ndarray:
        texts = [p.text for p in self.passages]
        if cache_dir is None:
            return self._embed(texts)
        digest = hashlib.sha256()
        digest.update(f"{self.model_name}@{revision}".encode())
        for text in texts:
            digest.update(b"\0" + text.encode("utf-8"))
        path = os.path.join(cache_dir, f"{digest.hexdigest()[:24]}.npy")
        if os.path.exists(path):
            return np.load(path)
        matrix = self._embed(texts)
        os.makedirs(cache_dir, exist_ok=True)
        np.save(path, matrix)
        return matrix

    def search(self, query: str, k: int = 10, object_type: str | None = None) -> list[Hit]:
        return self.search_many([query], k, object_type)[0]

    def search_many(
        self, queries: list[str], k: int = 10, object_type: str | None = None
    ) -> list[list[Hit]]:
        q = self._embed([self.query_prefix + text for text in queries])
        sims = q @ self.matrix.T
        if object_type is not None:
            sims[:, self.types != object_type] = -np.inf
        results = []
        for row in sims:
            # stable sort on -score: ties broken by corpus order, deterministic
            order = [i for i in np.argsort(-row, kind="stable")[:k] if np.isfinite(row[i])]
            results.append([
                Hit(self.passages[i], float(row[i]), rank) for rank, i in enumerate(order, 1)
            ])
        return results


def load_dense(name: str, passages: list[Passage], cache_dir: str | None = None) -> DenseRetriever:
    model_name, revision, prefix = DENSE_MODELS[name]
    return DenseRetriever(passages, model_name, revision, cache_dir, query_prefix=prefix)
