from __future__ import annotations

import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

logger = logging.getLogger(__name__)


class OllamaEmbedder:
    def __init__(self, base_url: str, model: str, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    async def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []

        t0 = time.perf_counter()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            response = await client.post(
                f"{self.base_url}/api/embed",
                json={"model": self.model, "input": texts},
            )
            if response.status_code == 404:
                logger.warning(
                    "Ollama /api/embed returned 404; falling back to /api/embeddings for %d text(s).",
                    len(texts),
                )
                vectors = []
                for text in texts:
                    r = await client.post(
                        f"{self.base_url}/api/embeddings",
                        json={"model": self.model, "prompt": text},
                    )
                    r.raise_for_status()
                    vectors.append(r.json()["embedding"])
            else:
                response.raise_for_status()
                payload = response.json()
                vectors = payload.get("embeddings") or [payload["embedding"]]

        if len(vectors) != len(texts):
            raise RuntimeError(
                f"Ollama returned {len(vectors)} embedding(s) for {len(texts)} input(s)."
            )

        logger.debug(
            "Embedded %d text(s) with %s in %.2fs.",
            len(texts),
            self.model,
            time.perf_counter() - t0,
        )
        return vectors


def collection_text(collection: dict[str, Any]) -> str:
    pieces: list[str] = []
    if name := collection.get("name"):
        pieces.append(name)
    if parent := collection.get("parent_name"):
        pieces.append(f"Parent collection: {parent}")

    for item in collection.get("items", []):
        if title := item.get("title"):
            pieces.append(title)
        if year := item.get("year"):
            pieces.append(str(year))
        pieces.extend(t for t in item.get("tags", []) if t)
        if abstract := item.get("abstract"):
            pieces.append(abstract[:700])

    return "\n".join(pieces)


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

    def _fingerprint(self, text: str) -> str:
        key = f"{self.embedder.model}\0{text}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()

    def _load_cache(self) -> dict[str, list[float]]:
        if not self.cache_file.exists():
            return {}
        try:
            data = json.loads(self.cache_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception as exc:
            logger.warning("Ignoring unreadable embedding cache %s: %s", self.cache_file, exc)
            return {}

    def _save_cache(self, cache: dict[str, list[float]]) -> None:
        self.cache_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.cache_file.with_suffix(f"{self.cache_file.suffix}.tmp")
        tmp.write_text(json.dumps(cache), encoding="utf-8")
        tmp.replace(self.cache_file)

    @staticmethod
    def _l2_normalise(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)

    def _classify(self, candidates: list[dict[str, Any]]) -> str:
        best = candidates[0]["score"]
        second = candidates[1]["score"] if len(candidates) > 1 else -1.0
        if best < self.min_similarity:
            return "low"
        if len(candidates) > 1 and (best - second) < self.min_margin:
            return "ambiguous"
        return "high"

    async def rank(self, question: str, catalog: list[dict[str, Any]]) -> dict[str, Any]:
        if not catalog or not question.strip():
            logger.info("Skipping collection ranking (catalog=%d, empty_question=%s).", len(catalog), not question.strip())
            return {"status": "empty", "candidates": []}

        texts = [collection_text(c) for c in catalog]
        fingerprints = [self._fingerprint(t) for t in texts]
        cache = self._load_cache()

        # Deduplicate cache misses so identical collections aren't embedded twice.
        missing: dict[str, str] = {
            fp: text for fp, text in zip(fingerprints, texts) if fp not in cache
        }
        logger.info(
            "Ranking %d collection(s) | cache_hits=%d | cache_misses=%d",
            len(catalog),
            len(catalog) - len(missing),
            len(missing),
        )

        if missing:
            missing_fps = list(missing.keys())
            vectors = await self.embedder.embed(list(missing.values()))
            cache.update(zip(missing_fps, vectors))
            self._save_cache(cache)

        matrix = self._l2_normalise(
            np.asarray([cache[fp] for fp in fingerprints], dtype=np.float32)
        )
        query_vec = self._l2_normalise(
            np.asarray((await self.embedder.embed([question]))[0], dtype=np.float32)
        )
        scores = matrix @ query_vec
        top_indices = np.argsort(scores)[::-1][: self.max_candidates]

        candidates = [
            {
                "key": (c := catalog[int(idx)])["key"],
                "name": c.get("name", ""),
                "parent_name": c.get("parent_name", ""),
                "score": round(float(scores[idx]), 4),
                "item_count": len(c.get("items", [])),
                "sample_titles": [
                    t for x in c.get("items", [])[:8] if (t := x.get("title"))
                ],
            }
            for idx in top_indices
        ]

        status = self._classify(candidates)
        logger.info(
            "Collection ranking complete | status=%s | top=%s",
            status,
            [(c["name"] or c["key"], c["score"]) for c in candidates[:3]],
        )
        return {"status": status, "candidates": candidates}