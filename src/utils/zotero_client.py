from __future__ import annotations

from typing import Any
from urllib.parse import quote
import httpx


class ZoteroError(RuntimeError):
    pass


class ZoteroClient:
    """Read-only client for Zotero Desktop's Local API."""

    def __init__(self, base_url: str, timeout: float = 30.0):
        self.base_url = base_url.rstrip("/") + "/"
        self.timeout = timeout

    async def _get(self, path: str, params: dict | None = None):
        url = self.base_url + path.lstrip("/")
        async with httpx.AsyncClient(timeout=self.timeout, follow_redirects=False, headers={
            "Host": "localhost",
        }, ) as client:
            response = await client.get(url, params=params)
            if response.status_code == 403:
                raise ZoteroError(
                    "Zotero Local API returned 403. Enable Settings → Advanced → "
                    "'Allow other applications on this computer to communicate with Zotero'."
                )
            response.raise_for_status()
            if not response.content:
                return None
            return response.json()

    async def collections(self) -> list[dict[str, Any]]:
        result = []
        start = 0
        limit = 100
        while True:
            batch = await self._get(
                "users/0/collections",
                {"format": "json", "limit": limit, "start": start},
            )
            if not batch:
                break
            result.extend(batch)
            if len(batch) < limit:
                break
            start += len(batch)
        return result

    async def collection_items(self, collection_key: str, limit: int = 100) -> list[dict]:
        result = []
        start = 0
        while True:
            batch = await self._get(
                f"users/0/collections/{quote(collection_key)}/items",
                {
                    "format": "json",
                    "include": "data",
                    "itemType": "-attachment",
                    "limit": min(max(limit, 1), 100),
                    "start": start,
                },
            )
            if not batch:
                break
            result.extend(batch)
            if len(batch) < min(max(limit, 1), 100):
                break
            start += len(batch)
        return result

    async def child_collections(self, collection_key: str) -> list[dict]:
        return await self._get(
            f"users/0/collections/{quote(collection_key)}/collections",
            {"format": "json", "limit": 100},
        ) or []

    async def item(self, item_key: str) -> dict:
        data = await self._get(
            f"users/0/items/{quote(item_key)}",
            {"format": "json", "include": "data"},
        )
        return data or {}

    async def item_children(self, item_key: str) -> list[dict]:
        return await self._get(
            f"users/0/items/{quote(item_key)}/children",
            {"format": "json", "include": "data", "limit": 100},
        ) or []

    async def search_items(self, query: str, limit: int = 20) -> list[dict]:
        # Zotero's local quicksearch endpoint returns item objects.
        return await self._get(
            "users/0/items",
            {
                "q": query,
                "qmode": "everything",
                "format": "json",
                "include": "data",
                "itemType": "-attachment",
                "limit": min(max(limit, 1), 100),
            },
        ) or []

    async def collection_catalog(self, max_items_per_collection: int = 40) -> list[dict]:
        collections = await self.collections()
        by_key = {c.get("key"): c for c in collections if c.get("key")}
        children: dict[str, list[str]] = {}
        for collection in collections:
            data = collection.get("data", {})
            parent = data.get("parentCollection")
            if parent:
                children.setdefault(parent, []).append(collection["key"])

        catalog = []
        for collection in collections:
            data = collection.get("data", {})
            key = collection.get("key")
            items = await self.collection_items(key, max_items_per_collection)
            records = []
            for item in items:
                d = item.get("data", {})
                records.append({
                    "key": item.get("key"),
                    "title": d.get("title") or d.get("shortTitle") or "",
                    "year": d.get("date", "")[:4] if d.get("date") else "",
                    "doi": d.get("DOI", ""),
                    "creators": [
                        " ".join(x for x in (c.get("firstName"), c.get("lastName")) if x)
                        for c in d.get("creators", [])[:5]
                    ],
                    "tags": [t.get("tag", "") for t in d.get("tags", [])],
                    "abstract": d.get("abstractNote", "")[:1200],
                    "item_type": d.get("itemType", ""),
                })
            parent_key = data.get("parentCollection")
            catalog.append({
                "key": key,
                "name": data.get("name", ""),
                "parent_key": parent_key,
                "parent_name": (
                    by_key.get(parent_key, {}).get("data", {}).get("name", "")
                    if parent_key else ""
                ),
                "child_keys": children.get(key, []),
                "items": records,
            })
        return catalog
