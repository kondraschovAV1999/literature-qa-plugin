from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from .zotero_client import ZoteroClient

logger = logging.getLogger(__name__)

_HASH_CHUNK_SIZE = 65536


def _safe_filename(name: str) -> str:
    cleaned = Path(name.replace("\\", "/")).name.replace("\x00", "").strip()
    return cleaned or "attachment.pdf"


def _item_data(item: Any) -> dict[str, Any]:
    return item.get("data", {}) if isinstance(item, dict) else {}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


class ZoteroSynchronizer:
    """Copies selected Zotero PDFs into a PaperQA working directory (read-only on Zotero)."""

    def __init__(
        self,
        client: ZoteroClient,
        storage_dir: str,
        linked_files_root: str = "",
        include_subcollections: bool = True,
    ):
        self.client = client
        self.storage_dir = Path(storage_dir).resolve()
        self.linked_files_root = (
            Path(linked_files_root).resolve() if linked_files_root else None
        )
        self.include_subcollections = include_subcollections

    async def _resolve_collection_keys(self, keys: list[str]) -> list[str]:
        if not self.include_subcollections:
            return list(dict.fromkeys(keys))
        return await self.client.descendant_collection_keys(keys, include_self=True)

    def _resolve_stored_pdf(self, attachment_key: str, filename: str) -> Path | None:
        if not attachment_key:
            return None
        folder = (self.storage_dir / attachment_key).resolve()
        if not folder.is_dir() or not folder.is_relative_to(self.storage_dir):
            return None

        candidate = (folder / filename).resolve()
        if candidate.is_file() and candidate.is_relative_to(folder):
            return candidate

        # Fallback if metadata filename/title differs from the actual PDF on disk.
        pdfs = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
        if len(pdfs) == 1:
            logger.debug(
                "Matched attachment %s via folder fallback: %s",
                attachment_key,
                pdfs[0].name,
            )
            return pdfs[0].resolve()
        return None

    def _resolve_linked_pdf(self, stored_path: str) -> Path | None:
        if not self.linked_files_root or not stored_path:
            return None
        raw = stored_path.split(":", 1)[1] if stored_path.startswith("attachments:") else stored_path
        raw = unquote(raw).replace("\\", "/").strip()
        if not raw:
            return None

        candidate = Path(raw).expanduser()
        if not candidate.is_absolute():
            candidate = self.linked_files_root / candidate
        candidate = candidate.resolve()

        if candidate.is_file() and candidate.is_relative_to(self.linked_files_root):
            return candidate
        return None

    def _attachment_path(self, attachment: dict[str, Any]) -> Path | None:
        data = _item_data(attachment)
        stored_path = data.get("path") or ""
        storage_name = (
            stored_path.split(":", 1)[1] if stored_path.startswith("storage:") else ""
        )
        filename = _safe_filename(
            data.get("filename") or storage_name or data.get("title") or ""
        )
        content_type = (data.get("contentType") or "").lower()

        if content_type != "application/pdf" and not filename.lower().endswith(".pdf"):
            return None

        link_mode = data.get("linkMode", "")
        if link_mode in {"imported_file", "imported_url"} or stored_path.startswith("storage:"):
            return self._resolve_stored_pdf(attachment.get("key", ""), filename)

        if link_mode == "linked_file":
            return self._resolve_linked_pdf(stored_path)

        return None

    @staticmethod
    def _prune_stale_pdfs(destination: Path, expected_names: set[str]) -> int:
        removed = 0
        for existing in destination.iterdir():
            if existing.is_file() and existing.suffix.lower() == ".pdf" and existing.name not in expected_names:
                try:
                    existing.unlink()
                    removed += 1
                except OSError as exc:
                    logger.warning("Failed to prune stale PDF %s: %s", existing.name, exc)
        return removed

    @staticmethod
    def _write_manifest(path: Path, manifest: dict[str, Any]) -> None:
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    async def sync(self, collection_keys: list[str], destination: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        selected_keys = await self._resolve_collection_keys(collection_keys)
        destination_path = Path(destination).resolve()
        destination_path.mkdir(parents=True, exist_ok=True)

        files: list[str] = []
        missing: list[dict[str, Any]] = []
        manifest_items: list[dict[str, Any]] = []
        expected_names: set[str] = set()
        seen_item_keys: set[str] = set()
        copied_count = 0
        unchanged_count = 0

        for collection_key in selected_keys:
            parent_items = await self.client.collection_items(collection_key, limit=None)
            for item in parent_items:
                item_key = item.get("key")
                if not item_key or item_key in seen_item_keys:
                    continue
                seen_item_keys.add(item_key)

                title = _item_data(item).get("title", "")
                children = await self.client.item_children(item_key)
                pdf_children = [
                    (att, src)
                    for att in children
                    if (src := self._attachment_path(att)) is not None
                ]

                if not pdf_children:
                    logger.debug("No accessible PDF for item %s (%r).", item_key, title)
                    missing.append({
                        "item_key": item_key,
                        "title": title,
                        "reason": "No accessible stored/linked PDF attachment found",
                    })
                    continue

                for attachment, source in pdf_children:
                    attachment_key = attachment.get("key", "")
                    target_name = f"{item_key}_{attachment_key}_{_safe_filename(source.name)}"
                    target = destination_path / target_name

                    try:
                        source_size = source.stat().st_size
                        source_hash = _sha256_file(source)
                        needs_copy = (
                            not target.exists()
                            or target.stat().st_size != source_size
                            or _sha256_file(target) != source_hash
                        )
                        if needs_copy:
                            shutil.copy2(source, target)
                            copied_count += 1
                            logger.debug("Copied %s -> %s", source, target.name)
                        else:
                            unchanged_count += 1
                    except OSError as exc:
                        logger.warning(
                            "Failed to sync PDF for item %s (%s): %s",
                            item_key,
                            source,
                            exc,
                        )
                        missing.append({
                            "item_key": item_key,
                            "title": title,
                            "reason": f"Failed to copy PDF: {exc}",
                        })
                        continue

                    expected_names.add(target_name)
                    files.append(str(target))
                    manifest_items.append({
                        "item_key": item_key,
                        "attachment_key": attachment_key,
                        "collection_key": collection_key,
                        "title": title,
                        "source_path": str(source),
                        "paperqa_path": str(target),
                        "sha256": source_hash,
                        "size": source_size,
                    })

        pruned_count = self._prune_stale_pdfs(destination_path, expected_names)
        manifest_path = destination_path / "zotero_manifest.json"
        self._write_manifest(
            manifest_path,
            {
                "collection_keys": selected_keys,
                "files": manifest_items,
                "missing_pdfs": missing,
            },
        )

        logger.info(
            "Synced %d collection(s) -> %s in %.2fs | total=%d copied=%d unchanged=%d pruned=%d missing=%d",
            len(selected_keys),
            destination_path.name,
            time.perf_counter() - t0,
            len(files),
            copied_count,
            unchanged_count,
            pruned_count,
            len(missing),
        )
        return {
            "collection_keys": selected_keys,
            "pdf_count": len(files),
            "files": files,
            "missing_pdfs": missing,
            "manifest": str(manifest_path),
        }