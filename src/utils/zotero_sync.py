from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from urllib.parse import unquote, urlparse
from typing import Any

from .zotero_client import ZoteroClient


def _safe_filename(name: str) -> str:
    name = Path(name).name.replace("\x00", "")
    return name or "attachment.pdf"


def _item_data(item: dict) -> dict:
    return item.get("data", {}) if isinstance(item, dict) else {}


class ZoteroSynchronizer:
    """Copies selected Zotero PDFs into a PaperQA working directory; Zotero is read-only."""

    def __init__(
        self,
        client: ZoteroClient,
        storage_dir: str,
        linked_files_root: str = "",
        include_subcollections: bool = True,
    ):
        self.client = client
        self.storage_dir = Path(storage_dir).resolve()
        self.linked_files_root = Path(linked_files_root).resolve() if linked_files_root else None
        self.include_subcollections = include_subcollections

    async def _descendant_keys(self, keys: list[str]) -> list[str]:
        if not self.include_subcollections:
            return list(dict.fromkeys(keys))
        result = []
        seen = set()
        queue = list(keys)
        while queue:
            key = queue.pop(0)
            if key in seen:
                continue
            seen.add(key)
            result.append(key)
            for child in await self.client.child_collections(key):
                child_key = child.get("key")
                if child_key and child_key not in seen:
                    queue.append(child_key)
        return result

    async def _attachment_path(self, attachment: dict) -> Path | None:
        data = _item_data(attachment)
        content_type = data.get("contentType", "")
        filename = _safe_filename(data.get("filename") or data.get("title") or "")
        if content_type != "application/pdf" and not filename.lower().endswith(".pdf"):
            return None

        link_mode = data.get("linkMode", "")
        stored_path = data.get("path", "")
        attachment_key = attachment.get("key", "")

        if link_mode in {"imported_file", "imported_url"} or stored_path.startswith("storage:"):
            candidate = (self.storage_dir / attachment_key / filename).resolve()
            if candidate.is_file() and candidate.is_relative_to(self.storage_dir):
                return candidate
            return None

        if link_mode == "linked_file" and self.linked_files_root:
            raw_path = stored_path
            if raw_path.startswith("attachments:"):
                raw_path = raw_path.split(":", 1)[1]
            candidate = Path(unquote(raw_path)).expanduser()
            if not candidate.is_absolute():
                candidate = self.linked_files_root / candidate
            candidate = candidate.resolve()
            if candidate.is_file() and candidate.is_relative_to(self.linked_files_root):
                return candidate
        return None

    async def sync(self, collection_keys: list[str], destination: str) -> dict[str, Any]:
        selected_keys = await self._descendant_keys(collection_keys)
        destination_path = Path(destination).resolve()
        destination_path.mkdir(parents=True, exist_ok=True)

        copied, missing, manifest_items = [], [], []
        seen_item_keys = set()

        for collection_key in selected_keys:
            parent_items = await self.client.collection_items(collection_key, 100)
            for item in parent_items:
                item_key = item.get("key")
                if not item_key or item_key in seen_item_keys:
                    continue
                seen_item_keys.add(item_key)
                data = _item_data(item)
                children = await self.client.item_children(item_key)
                pdf_children = []
                for attachment in children:
                    source = await self._attachment_path(attachment)
                    if source:
                        pdf_children.append((attachment, source))

                for attachment, source in pdf_children:
                    attachment_key = attachment.get("key")
                    safe_title = _safe_filename(source.name)
                    target_name = f"{item_key}_{attachment_key}_{safe_title}"
                    target = destination_path / target_name
                    source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
                    if not target.exists() or hashlib.sha256(target.read_bytes()).hexdigest() != source_hash:
                        shutil.copy2(source, target)
                    copied.append(str(target))
                    manifest_items.append({
                        "item_key": item_key,
                        "attachment_key": attachment_key,
                        "collection_key": collection_key,
                        "title": data.get("title", ""),
                        "source_path": str(source),
                        "paperqa_path": str(target),
                        "sha256": source_hash,
                        "size": source.stat().st_size,
                    })

                if not pdf_children:
                    missing.append({
                        "item_key": item_key,
                        "title": data.get("title", ""),
                        "reason": "No accessible stored/linked PDF attachment found",
                    })

        manifest = {
            "collection_keys": selected_keys,
            "files": manifest_items,
            "missing_pdfs": missing,
        }
        (destination_path / "zotero_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return {
            "collection_keys": selected_keys,
            "pdf_count": len(copied),
            "files": copied,
            "missing_pdfs": missing,
            "manifest": str(destination_path / "zotero_manifest.json"),
        }
