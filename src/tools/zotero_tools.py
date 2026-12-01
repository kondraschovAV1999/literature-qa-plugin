"""
title: Zotero Local Library
author: Local Literature RAG
version: 0.2.0
description: Read-only collection, item, and attachment discovery for Zotero Desktop.
requirements: httpx
"""

from __future__ import annotations

import logging
import time
from typing import Any

from pydantic import BaseModel, Field

from src.utils.zotero_client import ZoteroClient

_EXCLUDED_ITEM_TYPES = {"attachment", "note", "annotation"}


class Tools:
    class Valves(BaseModel):
        LOG_LEVEL: str = Field(
            default="INFO",
            description="Logging verbosity: DEBUG, INFO, WARNING, or ERROR.",
        )
        ZOTERO_API_BASE: str = Field(
            default="http://host.docker.internal:23119/api/",
            description="Zotero Desktop Local API base URL",
        )
        REQUEST_TIMEOUT: int = Field(default=30, ge=5, le=180)
        CATALOG_ITEMS_PER_COLLECTION: int = Field(default=40, ge=0, le=100)
        INCLUDE_SUBCOLLECTIONS: bool = True

    def __init__(self):
        self.valves = self.Valves()
        self.logger = logging.getLogger("zotero_local_library_tools")
        self.logger.propagate = False
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(
                logging.Formatter("%(asctime)s [%(levelname)s] %(name)s - %(message)s")
            )
            self.logger.addHandler(handler)

    def _configure_logger(self) -> None:
        level = getattr(logging, self.valves.LOG_LEVEL.upper(), logging.INFO)
        self.logger.setLevel(level)
        logging.getLogger("src.utils").setLevel(level)

    def _client(self) -> ZoteroClient:
        return ZoteroClient(self.valves.ZOTERO_API_BASE, self.valves.REQUEST_TIMEOUT)

    @staticmethod
    def _is_pdf_attachment(data: dict[str, Any]) -> bool:
        content_type = (data.get("contentType") or "").lower()
        filename = (data.get("filename") or "").lower()
        path = (data.get("path") or "").lower()
        return (
                content_type == "application/pdf"
                or filename.endswith(".pdf")
                or path.endswith(".pdf")
        )

    async def zotero_get_collection_catalog(self) -> dict[str, Any]:
        """Return collection names, hierarchy, and representative item metadata for semantic collection selection."""
        self._configure_logger()
        t0 = time.perf_counter()
        async with self._client() as client:
            catalog = await client.collection_catalog(
                max_items_per_collection=self.valves.CATALOG_ITEMS_PER_COLLECTION,
                include_subcollections=self.valves.INCLUDE_SUBCOLLECTIONS,
            )
        self.logger.info(
            "zotero_get_collection_catalog -> %d collection(s) in %.2fs",
            len(catalog),
            time.perf_counter() - t0,
        )
        return {"collections": catalog, "count": len(catalog)}

    async def zotero_search_collections(self, query: str, limit: int = 15) -> dict[str, Any]:
        """Search Zotero collection names and hierarchical paths using a text query."""
        self._configure_logger()
        query_terms = [x.lower() for x in (query or "").split() if x.strip()]
        if not query_terms:
            return {"matches": []}

        t0 = time.perf_counter()
        capped_limit = max(1, min(limit, 50))
        async with self._client() as client:
            catalog = await client.collection_catalog(
                max_items_per_collection=0,
                include_subcollections=False,
            )

        matches = []
        for c in catalog:
            haystack = f"{c.get('path', '')} {c.get('name', '')}".lower()
            score = sum(term in haystack for term in query_terms)
            if score:
                matches.append({
                    "key": c["key"],
                    "name": c.get("name", ""),
                    "path": c.get("path", ""),
                    "parent_name": c.get("parent_name", ""),
                    "score": score,
                })
        matches.sort(key=lambda x: (-x["score"], x["path"]))
        result = matches[:capped_limit]
        self.logger.info(
            "zotero_search_collections query=%r -> %d match(es) in %.2fs",
            query,
            len(result),
            time.perf_counter() - t0,
        )
        return {"matches": result}

    async def zotero_list_collections(
            self,
            parent_key: str = "",
            recursive: bool = False,
    ) -> dict[str, Any]:
        """List Zotero collections, optionally under one parent and including nested descendants."""
        self._configure_logger()
        t0 = time.perf_counter()
        async with self._client() as client:
            all_cols = await client.collections()
            by_key, children = client._build_hierarchy(all_cols)

            if not parent_key:
                keys = list(by_key.keys())
            elif recursive:
                keys = client._walk_descendants([parent_key], children, include_self=False)
            else:
                keys = children.get(parent_key, [])

            collections = [
                {
                    "key": k,
                    "name": by_key[k].get("data", {}).get("name", ""),
                    "path": " / ".join(client._collection_path(k, by_key)),
                    "parent_key": by_key[k].get("data", {}).get("parentCollection") or None,
                }
                for k in keys
                if k in by_key
            ]

        self.logger.info(
            "zotero_list_collections parent_key=%r recursive=%s -> %d collection(s) in %.2fs",
            parent_key,
            recursive,
            len(collections),
            time.perf_counter() - t0,
        )
        return {"collections": collections}

    async def zotero_get_collection_items(
            self,
            collection_keys: list[str],
            include_subcollections: bool = True,
            limit_per_collection: int = 100,
    ) -> dict[str, Any]:
        """Retrieve bibliographic metadata and PDF attachment metadata for the supplied Zotero collection keys."""
        self._configure_logger()
        if not collection_keys:
            return {"items": [], "collection_keys_included": []}

        t0 = time.perf_counter()
        capped_limit = max(1, min(limit_per_collection, 100))

        async with self._client() as client:
            resolved_keys = (
                await client.descendant_collection_keys(collection_keys, include_self=True)
                if include_subcollections
                else list(dict.fromkeys(collection_keys))
            )

            output: list[dict[str, Any]] = []
            seen_items: set[str] = set()

            for key in resolved_keys:
                items = await client.collection_items(key, limit=capped_limit)
                for item in items:
                    item_key = item.get("key")
                    data = item.get("data", {})
                    if (
                            not item_key
                            or item_key in seen_items
                            or data.get("itemType") in _EXCLUDED_ITEM_TYPES
                    ):
                        continue
                    seen_items.add(item_key)

                    children = await client.item_children(item_key)
                    attachments = [
                        {
                            "key": child.get("key"),
                            "filename": d.get("filename") or d.get("path"),
                            "linkMode": d.get("linkMode"),
                            "contentType": d.get("contentType"),
                        }
                        for child in children
                        if self._is_pdf_attachment(d := child.get("data", {}))
                    ]
                    output.append({
                        "key": item_key,
                        "collection_key": key,
                        "title": data.get("title") or data.get("shortTitle") or "",
                        "date": data.get("date", ""),
                        "doi": data.get("DOI", ""),
                        "creators": data.get("creators", [])[:8],
                        "tags": [t["tag"] for t in data.get("tags", []) if t.get("tag")],
                        "abstract": (data.get("abstractNote") or "")[:1500],
                        "attachments": attachments,
                    })

        self.logger.info(
            "zotero_get_collection_items roots=%s include_sub=%s -> %d item(s) across %d collection(s) in %.2fs",
            collection_keys,
            include_subcollections,
            len(output),
            len(resolved_keys),
            time.perf_counter() - t0,
        )
        return {"items": output, "collection_keys_included": resolved_keys}

    async def zotero_search_items(self, query: str, limit: int = 20) -> dict[str, Any]:
        """Search Zotero item metadata across the library; use only when the user asks for library-wide search or collection discovery is insufficient."""
        self._configure_logger()
        if not (query or "").strip():
            return {"items": []}

        t0 = time.perf_counter()
        capped_limit = max(1, min(limit, 100))
        async with self._client() as client:
            rows = await client.search_items(query, limit=capped_limit)

        items = [
            {
                "key": x.get("key"),
                "title": d.get("title") or d.get("shortTitle") or "",
                "date": d.get("date", ""),
                "doi": d.get("DOI", ""),
                "tags": [t["tag"] for t in d.get("tags", []) if t.get("tag")],
            }
            for x in rows
            if (d := x.get("data", {})).get("itemType") not in _EXCLUDED_ITEM_TYPES
        ]
        self.logger.info(
            "zotero_search_items query=%r -> %d item(s) in %.2fs",
            query,
            len(items),
            time.perf_counter() - t0,
        )
        return {"items": items}
