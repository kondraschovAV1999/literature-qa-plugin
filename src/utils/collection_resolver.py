from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import httpx
import numpy as np


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        async with httpx.AsyncClient(timeout=self.timeout, headers={
            "Host": "localhost",
        }, ) as client:
            # /api/embed is the current Ollama batch embedding endpoint.
            response = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": texts},
            )
            if response.status_code == 404:
                # Compatibility fallback for older Ollama releases.
                vectors = []
                for text in texts:
                    r = await client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": text},
                    )
                    r.raise_for_status()
                    vectors.append(r.json()["embedding"])
                return vectors
            response.raise_for_status()
            payload = response.json()
            return payload.get("embeddings") or [payload["embedding"]]


def collection_text(collection: dict[str, Any]) -> str:
    pieces = [
        collection.get("name", ""),
        f"Parent collection: {collection.get('parent_name', '')}",
    ]
    for item in collection.get("items", []):
        title = item.get("title", "")
        if title:
            pieces.append(title)
        if item.get("year"):
            pieces.append(str(item["year"]))
        pieces.extend(item.get("tags", []))
        if item.get("abstract"):
            pieces.append(item["abstract"][:700])
    return "\n".join(x for x in pieces if x)


class CollectionResolver:
    """Ranks collections by cosine similarity and caches their embeddings."""

    def __init__(
            self,
            embedder: OllamaEmbedder,
            cache_file: str,
            min_similarity: float = 0.35,
            min_margin: float = 0.035,
            max_candidates: int = 5,
    ):
        self.embedder = embedder
        self.cache_file = Path(cache_file)
        self.min_similarity = min_similarity
        self.min_margin = min_margin
        self.max_candidates = max_candidates

    @staticmethod
    def _normalise(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    async def rank(self, question: str, catalog: list[dict]) -> dict:
        if not catalog:
            return {"status": "empty", "candidates": []}

        texts = [collection_text(c) for c in catalog]
        fingerprints = [
            hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts
        ]
        cache = {}
        if self.cache_file.exists():
            try:
                cache = json.loads(self.cache_file.read_text(encoding="utf-8"))
            except Exception:
                cache = {}

        missing_indices = [
            i for i, fingerprint in enumerate(fingerprints)
            if fingerprint not in cache
        ]
        if missing_indices:
            vectors = await self.embedder.embed([texts[i] for i in missing_indices])
            for idx, vector in zip(missing_indices, vectors):
                cache[fingerprints[idx]] = vector
            self.cache_file.parent.mkdir(parents=True, exist_ok=True)
            self.cache_file.write_text(
                json.dumps(cache), encoding="utf-8"
            )

        matrix = np.asarray([cache[f] for f in fingerprints], dtype=np.float32)
        query_vector = np.asarray(
            (await self.embedder.embed([question]))[0], dtype=np.float32
        )
        matrix = self._normalise(matrix)
        query_vector = query_vector / max(float(np.linalg.norm(query_vector)), 1e-12)
        scores = matrix @ query_vector
        ranked_indices = np.argsort(scores)[::-1][: self.max_candidates]

        candidates = []
        for idx in ranked_indices:
            c = catalog[int(idx)]
            candidates.append({
                "key": c["key"],
                "name": c.get("name", ""),
                "parent_name": c.get("parent_name", ""),
                "score": round(float(scores[idx]), 4),
                "item_count": len(c.get("items", [])),
                "sample_titles": [
                    x.get("title", "") for x in c.get("items", [])[:8]
                    if x.get("title")
                ],
            })

        best = candidates[0]["score"]
        second = candidates[1]["score"] if len(candidates) > 1 else -1.0
        if best < self.min_similarity:
            status = "low"
        elif len(candidates) > 1 and (best - second) < self.min_margin:
            status = "ambiguous"
        else:
            status = "high"
        return {"status": status, "candidates": candidates}
