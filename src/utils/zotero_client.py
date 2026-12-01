from __future__ import annotations

import logging
import re
import time
from collections import deque
from typing import Any
from urllib.parse import quote

import httpx

logger = logging.getLogger(__name__)

_YEAR_RE = re.compile(r"\b(1[0-9]{3}|2[0-9]{3})\b")
_EXCLUDED_CATALOG_TYPES = {"attachment", "note", "annotation"}


class ZoteroError(RuntimeError):
    pass


def _extract_year(date_str: str) -> str:
    match = _YEAR_RE.search(date_str or "")
    return match.group(0) if match else ""


def _format_creator(creator: dict[str, Any]) -> str:
    if name := creator.get("name"):
        return str(name).strip()
    return " ".join(
        part.strip()
        for part in (creator.get("firstName"), creator.get("lastName"))
        if part
    )


class ZoteroClient:
    """Read-only async client for Zotero Desktop's Local API."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/") + "/"
        self.client = httpx.AsyncClient(
            timeout=timeout,
            follow_redirects=False,
            headers={"Host": "localhost:23119"},
        )

    async def __aenter__(self) -> ZoteroClient:
        return self

    async def __aexit__(self, *_: Any) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self.client.aclose()

    async def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        url = self.base_url + path.lstrip("/")
        t0 = time.perf_counter()
        try:
            response = await self.client.get(url, params=params)
        except httpx.HTTPError as exc:
            logger.error("Zotero request failed for %s: %s", path, exc)
            raise ZoteroError(f"Could not reach Zotero Local API at {self.base_url}: {exc}") from exc

        logger.debug(
            "GET %s params=%s -> %d (%.2fs)",
            path,
            params,
            response.status_code,
            time.perf_counter() - t0,
        )

        if response.status_code == 403:
            raise ZoteroError(
                "Zotero Local API returned 403. Enable Settings → Advanced → "
                "'Allow other applications on this computer to communicate with Zotero'."
            )

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            logger.error("Zotero API error %d on %s", response.status_code, path)
            raise ZoteroError(f"Zotero API returned HTTP {response.status_code} for {path}") from exc

        return response.json() if response.content else None

    async def _get_paginated(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        limit: int | None = None,
        page_size: int = 100,
    ) -> list[dict[str, Any]]:
        """Fetch paginated results, capping total records at `limit` (None = all)."""
        if limit is not None and limit <= 0:
            return []

        base_params = dict(params or {})
        results: list[dict[str, Any]] = []
        start = 0

        while True:
            remaining = None if limit is None else limit - len(results)
            if remaining is not None and remaining <= 0:
                break
            batch_limit = page_size if remaining is None else min(page_size, remaining)
            batch = await self._get(
                path,
                {**base_params, "format": "json", "limit": batch_limit, "start": start},
            )
            if not batch:
                break
            results.extend(batch)
            if len(batch) < batch_limit:
                break
            start += len(batch)

        return results[:limit] if limit is not None else results

    async def collections(self) -> list[dict[str, Any]]:
        cols = await self._get_paginated("users/0/collections")
        logger.debug("Fetched %d Zotero collection(s).", len(cols))
        return cols

    @staticmethod
    def _build_hierarchy(
        collections: list[dict[str, Any]],
    ) -> tuple[dict[str, dict[str, Any]], dict[str, list[str]]]:
        by_key: dict[str, dict[str, Any]] = {}
        children: dict[str, list[str]] = {}
        for col in collections:
            key = col.get("key")
            if not key:
                continue
            by_key[key] = col
            parent = col.get("data", {}).get("parentCollection") or None
            if parent:
                children.setdefault(parent, []).append(key)
        return by_key, children

    @staticmethod
    def _walk_descendants(
        root_keys: list[str],
        children: dict[str, list[str]],
        include_self: bool = True,
    ) -> list[str]:
        """Breadth-first traversal across arbitrary nesting depth with cycle protection."""
        visited: set[str] = set()
        ordered: list[str] = []
        queue: deque[str] = deque()

        for root in root_keys:
            if root not in visited:
                visited.add(root)
                queue.append(root)
                if include_self:
                    ordered.append(root)

        while queue:
            current = queue.popleft()
            for child in children.get(current, []):
                if child not in visited:
                    visited.add(child)
                    ordered.append(child)
                    queue.append(child)

        return ordered

    @staticmethod
    def _collection_path(
        key: str,
        by_key: dict[str, dict[str, Any]],
    ) -> list[str]:
        parts: list[str] = []
        seen: set[str] = set()
        cursor: str | None = key
        while cursor and cursor not in seen and cursor in by_key:
            seen.add(cursor)
            data = by_key[cursor].get("data", {})
            parts.append(data.get("name") or cursor)
            cursor = data.get("parentCollection") or None
        parts.reverse()
        return parts

    async def descendant_collection_keys(
        self,
        root_keys: str | list[str],
        collections: list[dict[str, Any]] | None = None,
        include_self: bool = True,
    ) -> list[str]:
        """Return all nested collection keys under `root_keys` (breadth-first, deduplicated)."""
        roots = [root_keys] if isinstance(root_keys, str) else list(root_keys)
        all_cols = collections if collections is not None else await self.collections()
        _, children = self._build_hierarchy(all_cols)
        resolved = self._walk_descendants(roots, children, include_self=include_self)
        logger.debug("Resolved %d collection key(s) from root(s) %s.", len(resolved), roots)
        return resolved

    async def child_collections(
        self,
        collection_key: str,
        recursive: bool = False,
    ) -> list[dict[str, Any]]:
        if not recursive:
            return await self._get_paginated(
                f"users/0/collections/{quote(collection_key)}/collections"
            )
        all_cols = await self.collections()
        by_key, children = self._build_hierarchy(all_cols)
        descendant_keys = self._walk_descendants([collection_key], children, include_self=False)
        return [by_key[k] for k in descendant_keys if k in by_key]

    async def collection_items(
        self,
        collection_key: str,
        limit: int | None = None,
        include_subcollections: bool = False,
    ) -> list[dict[str, Any]]:
        if limit is not None and limit <= 0:
            return []

        if not include_subcollections:
            return await self._get_paginated(
                f"users/0/collections/{quote(collection_key)}/items",
                params={"include": "data", "itemType": "-attachment"},
                limit=limit,
            )

        keys = await self.descendant_collection_keys(collection_key, include_self=True)
        seen_items: set[str] = set()
        merged: list[dict[str, Any]] = []
        for key in keys:
            remaining = None if limit is None else limit - len(merged)
            if remaining is not None and remaining <= 0:
                break
            batch = await self._get_paginated(
                f"users/0/collections/{quote(key)}/items",
                params={"include": "data", "itemType": "-attachment"},
                limit=remaining,
            )
            for item in batch:
                item_key = item.get("key")
                if item_key and item_key in seen_items:
                    continue
                if item_key:
                    seen_items.add(item_key)
                merged.append(item)

        logger.debug(
            "Fetched %d deduplicated item(s) across %d collection(s) under %s.",
            len(merged),
            len(keys),
            collection_key,
        )
        return merged[:limit] if limit is not None else merged

    async def item(self, item_key: str) -> dict[str, Any]:
        return await self._get(
            f"users/0/items/{quote(item_key)}",
            {"format": "json", "include": "data"},
        ) or {}

    async def item_children(self, item_key: str) -> list[dict[str, Any]]:
        return await self._get_paginated(
            f"users/0/items/{quote(item_key)}/children",
            params={"include": "data"},
        )

    async def search_items(self, query: str, limit: int = 20) -> list[dict[str, Any]]:
        items = await self._get_paginated(
            "users/0/items",
            params={"q": query, "qmode": "everything", "include": "data", "itemType": "-attachment"},
            limit=limit,
        )
        logger.info("Zotero search %r returned %d item(s).", query, len(items))
        return items

    @staticmethod
    def _summarize_item(item: dict[str, Any]) -> dict[str, Any] | None:
        d = item.get("data", {})
        item_type = d.get("itemType", "")
        if item_type in _EXCLUDED_CATALOG_TYPES:
            return None
        return {
            "key": item.get("key"),
            "title": d.get("title") or d.get("shortTitle") or "",
            "year": _extract_year(d.get("date", "")),
            "doi": d.get("DOI", ""),
            "creators": [
                name
                for c in d.get("creators", [])[:5]
                if (name := _format_creator(c))
            ],
            "tags": [t["tag"] for t in d.get("tags", []) if t.get("tag")],
            "abstract": (d.get("abstractNote") or "")[:1200],
            "item_type": item_type,
        }

    async def collection_catalog(
        self,
        max_items_per_collection: int = 40,
        include_subcollections: bool = True,
    ) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        collections = await self.collections()
        by_key, children = self._build_hierarchy(collections)

        # Fetch direct items once per collection.
        direct_records: dict[str, list[dict[str, Any]]] = {}
        for key in by_key:
            raw_items = await self.collection_items(key, limit=max_items_per_collection)
            direct_records[key] = [
                rec for item in raw_items if (rec := self._summarize_item(item)) is not None
            ]

        catalog: list[dict[str, Any]] = []
        for key, col in by_key.items():
            data = col.get("data", {})
            parent_key = data.get("parentCollection") or None
            descendant_keys = self._walk_descendants([key], children, include_self=False)
            path_parts = self._collection_path(key, by_key)

            if include_subcollections and descendant_keys:
                seen_item_keys: set[str] = set()
                records: list[dict[str, Any]] = []
                for scope_key in (key, *descendant_keys):
                    for rec in direct_records.get(scope_key, []):
                        item_key = rec.get("key")
                        if item_key and item_key in seen_item_keys:
                            continue
                        if item_key:
                            seen_item_keys.add(item_key)
                        records.append(rec)
                        if len(records) >= max_items_per_collection:
                            break
                    if len(records) >= max_items_per_collection:
                        break
            else:
                records = direct_records.get(key, [])

            catalog.append({
                "key": key,
                "name": data.get("name", ""),
                "path": " / ".join(path_parts),
                "depth": len(path_parts) - 1,
                "parent_key": parent_key,
                "parent_name": (
                    by_key.get(parent_key, {}).get("data", {}).get("name", "")
                    if parent_key
                    else ""
                ),
                "child_keys": children.get(key, []),
                "descendant_keys": descendant_keys,
                "items": records,
            })

        logger.info(
            "Built Zotero catalog for %d collection(s) in %.2fs (include_subcollections=%s).",
            len(catalog),
            time.perf_counter() - t0,
            include_subcollections,
        )
        return catalog