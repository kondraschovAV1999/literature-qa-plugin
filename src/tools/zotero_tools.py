"""
title: Zotero Local Library
author: Local Literature RAG
version: 0.1.0
description: Read-only collection, item, and attachment discovery for Zotero Desktop.
requirements: httpx
"""

from pydantic import BaseModel, Field
from src.utils.zotero_client import ZoteroClient


class Tools:
    class Valves(BaseModel):
        ZOTERO_API_BASE: str = Field(
            default="http://host.docker.internal:23119/api/",
            description="Zotero Desktop Local API base URL",
        )
        REQUEST_TIMEOUT: int = Field(default=30, ge=5, le=180)
        CATALOG_ITEMS_PER_COLLECTION: int = Field(default=40, ge=0, le=100)

    def __init__(self):
        self.valves = self.Valves()

    def _client(self):
        return ZoteroClient(self.valves.ZOTERO_API_BASE, self.valves.REQUEST_TIMEOUT)

    async def zotero_get_collection_catalog(self) -> dict:
        """Return collection names, hierarchy, and representative item metadata for semantic collection selection."""
        catalog = await self._client().collection_catalog(
            self.valves.CATALOG_ITEMS_PER_COLLECTION
        )
        return {"collections": catalog, "count": len(catalog)}

    async def zotero_search_collections(self, query: str, limit: int = 15) -> dict:
        """Search Zotero collection names and hierarchical paths using a text query."""
        query_terms = [x.lower() for x in query.split() if x.strip()]
        catalog = await self._client().collection_catalog(0)
        matches = []
        for c in catalog:
            haystack = f"{c.get('name', '')} {c.get('parent_name', '')}".lower()
            score = sum(term in haystack for term in query_terms)
            if score:
                matches.append({
                    "key": c["key"],
                    "name": c.get("name", ""),
                    "parent_name": c.get("parent_name", ""),
                    "score": score,
                })
        matches.sort(key=lambda x: x["score"], reverse=True)
        return {"matches": matches[:max(1, min(limit, 50))]}

    async def zotero_list_collections(self, parent_key: str = "", recursive: bool = False) -> dict:
        """List Zotero collections, optionally under one parent and including nested descendants."""
        client = self._client()
        if not parent_key:
            rows = await client.collections()
            return {
                "collections": [
                    {
                        "key": x.get("key"),
                        "name": x.get("data", {}).get("name", ""),
                        "parent_key": x.get("data", {}).get("parentCollection"),
                    }
                    for x in rows
                ]
            }
        result, queue, seen = [], [parent_key], set()
        while queue:
            current = queue.pop(0)
            if current in seen:
                continue
            seen.add(current)
            children = await client.child_collections(current)
            for child in children:
                key = child.get("key")
                result.append({
                    "key": key,
                    "name": child.get("data", {}).get("name", ""),
                    "parent_key": current,
                })
                if recursive and key:
                    queue.append(key)
        return {"collections": result}

    async def zotero_get_collection_items(
        self, collection_keys: list[str], include_subcollections: bool = True, limit_per_collection: int = 100
    ) -> dict:
        """Retrieve bibliographic metadata and PDF attachment metadata for the supplied Zotero collection keys."""
        client = self._client()
        output = []
        visited = set()
        for root_key in collection_keys:
            queue = [root_key]
            while queue:
                key = queue.pop(0)
                if key in visited:
                    continue
                visited.add(key)
                items = await client.collection_items(key, limit_per_collection)
                for item in items:
                    item_key = item.get("key")
                    data = item.get("data", {})
                    children = await client.item_children(item_key) if item_key else []
                    attachments = []
                    for child in children:
                        d = child.get("data", {})
                        if d.get("contentType") == "application/pdf" or str(d.get("filename", "")).lower().endswith(".pdf"):
                            attachments.append({
                                "key": child.get("key"),
                                "filename": d.get("filename"),
                                "linkMode": d.get("linkMode"),
                                "contentType": d.get("contentType"),
                            })
                    output.append({
                        "key": item_key,
                        "collection_key": key,
                        "title": data.get("title", ""),
                        "date": data.get("date", ""),
                        "doi": data.get("DOI", ""),
                        "creators": data.get("creators", [])[:8],
                        "tags": [t.get("tag", "") for t in data.get("tags", [])],
                        "abstract": data.get("abstractNote", "")[:1500],
                        "attachments": attachments,
                    })
                if include_subcollections:
                    for child in await client.child_collections(key):
                        if child.get("key"):
                            queue.append(child["key"])
        return {"items": output, "collection_keys_included": list(visited)}

    async def zotero_search_items(self, query: str, limit: int = 20) -> dict:
        """Search Zotero item metadata across the library; use only when the user asks for library-wide search or collection discovery is insufficient."""
        rows = await self._client().search_items(query, limit)
        return {
            "items": [
                {
                    "key": x.get("key"),
                    "title": x.get("data", {}).get("title", ""),
                    "date": x.get("data", {}).get("date", ""),
                    "doi": x.get("data", {}).get("DOI", ""),
                    "tags": [t.get("tag", "") for t in x.get("data", {}).get("tags", [])],
                }
                for x in rows
            ]
        }
