"""
title: Zotero + PaperQA2 Literature Assistant
author: Local Literature RAG
version: 0.2.0
description: Self-contained Zotero + PaperQA2 literature assistant with semantic collection matching.
requirements: paper-qa==2026.8.12, fhlmi==0.46.0, litellm, httpx, numpy, pydantic
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from pathlib import Path
from typing import Any

import litellm
from pydantic import BaseModel, Field

from src.utils.collection_resolver import CollectionResolver, OllamaEmbedder
from src.utils.paperqa_engine import ask_literature, build_settings
from src.utils.scope_orchestrator import ScopeOrchestrator
from src.utils.zotero_client import ZoteroClient
from src.utils.zotero_sync import ZoteroSynchronizer

litellm.suppress_debug_info = True


class _SecretRedactingFilter(logging.Filter):
    _TOKEN_RE = re.compile(r"(Bearer\s+[A-Za-z0-9._\-]+|sk-[A-Za-z0-9_\-]{12,})", re.I)

    def __init__(self, secrets: list[str]):
        super().__init__()
        self._secrets = [s for s in secrets if s]

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        redacted = msg
        for secret in self._secrets:
            redacted = redacted.replace(secret, "***REDACTED***")
        redacted = self._TOKEN_RE.sub("***REDACTED***", redacted)
        if redacted != msg:
            record.msg, record.args = redacted, ()
        return True


class Pipe:
    class Valves(BaseModel):
        LOG_LEVEL: str = Field(default="INFO", description="DEBUG, INFO, WARNING, or ERROR.")

        # Zotero
        ZOTERO_API_BASE: str = Field(default="http://host.docker.internal:23119/api/")
        ZOTERO_STORAGE_DIR: str = Field(default="/data/zotero-storage")
        ZOTERO_LINKED_FILES_ROOT: str = Field(default="")
        INCLUDE_SUBCOLLECTIONS: bool = True
        CATALOG_ITEMS_PER_COLLECTION: int = Field(default=40, ge=0, le=100)

        # Storage
        WORKING_DIRECTORY: str = "/data/literature"
        INDEX_DIRECTORY: str = "/data/paperqa-index"
        CATALOG_CACHE: str = "/data/state/collection_embeddings.json"
        CONVERSATION_STATE_DIRECTORY: str = "/data/state/conversations"

        # Orchestration LLM
        ORCHESTRATOR_MODEL: str = "deepseek/deepseek-chat"
        ORCHESTRATOR_API_BASE: str = "https://api.deepseek.com"
        ORCHESTRATOR_API_KEY: str = Field(
            default="",
            json_schema_extra={"input": {"type": "password"}},
        )
        ORCHESTRATOR_TIMEOUT: int = Field(default=180, ge=10, le=900)
        MAX_TOOL_ITERATIONS: int = Field(default=5, ge=1, le=12)

        # PaperQA2 LLM
        PAPERQA_LLM_MODEL: str = "deepseek/deepseek-chat"
        PAPERQA_LLM_API_BASE: str = "https://api.deepseek.com"
        PAPERQA_LLM_API_KEY: str = Field(
            default="",
            json_schema_extra={"input": {"type": "password"}},
        )
        PAPERQA_TIMEOUT: int = Field(default=300, ge=30, le=1800)

        # Embeddings
        EMBEDDING_MODEL: str = "ollama/nomic-embed-text"
        EMBEDDING_API_BASE: str = "http://ollama:11434"
        EMBEDDING_API_KEY: str = Field(
            default="",
            json_schema_extra={"input": {"type": "password"}},
        )
        RESOLVER_EMBEDDING_MODEL: str = "nomic-embed-text"
        RESOLVER_MIN_SIMILARITY: float = Field(default=0.35, ge=-1, le=1)
        RESOLVER_MIN_MARGIN: float = Field(default=0.035, ge=0, le=1)
        RESOLVER_MAX_CANDIDATES: int = Field(default=5, ge=1, le=20)

        # PaperQA parsing/retrieval
        CHUNK_CHARS: int = Field(default=3000, ge=500, le=12000)
        CHUNK_OVERLAP: int = Field(default=200, ge=0, le=2000)
        EVIDENCE_K: int = Field(default=10, ge=1, le=50)
        ANSWER_MAX_SOURCES: int = Field(default=8, ge=1, le=30)

    def __init__(self):
        self.valves = self.Valves()
        self.logger = logging.getLogger("zotero_paperqa_pipe")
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
        secrets = [
            self.valves.ORCHESTRATOR_API_KEY,
            self.valves.PAPERQA_LLM_API_KEY,
            self.valves.EMBEDDING_API_KEY,
        ]
        for handler in self.logger.handlers:
            handler.filters = [
                f for f in handler.filters if not isinstance(f, _SecretRedactingFilter)
            ]
            handler.addFilter(_SecretRedactingFilter(secrets))

    async def _emit(self, emitter, description: str, done: bool = False) -> None:
        if emitter:
            await emitter({"type": "status", "data": {"description": description, "done": done}})

    @staticmethod
    def _extract_text(content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return " ".join(x.get("text", "") for x in content if isinstance(x, dict))
        return ""

    @classmethod
    def _split_latest_user_turn(cls, messages: list[dict]) -> tuple[str, list[dict[str, str]]]:
        for idx in range(len(messages) - 1, -1, -1):
            if messages[idx].get("role") == "user":
                history = [
                    {"role": m["role"], "content": text}
                    for m in messages[:idx]
                    if m.get("role") in {"user", "assistant"}
                    and (text := cls._extract_text(m.get("content", "")))
                ]
                return cls._extract_text(messages[idx].get("content", "")), history
        return "", []

    def _state_path(self, conversation_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", conversation_id)[:100]
        return Path(self.valves.CONVERSATION_STATE_DIRECTORY) / f"{safe}.json"

    def _load_state(self, conversation_id: str) -> dict[str, Any]:
        path = self._state_path(conversation_id)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            self.logger.warning("Failed to load state %s: %s", path.name, exc)
            return {}

    def _save_state(self, conversation_id: str, state: dict[str, Any]) -> None:
        path = self._state_path(conversation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    async def pipe(
        self,
        body: dict,
        __event_emitter__=None,
        __chat_id__: str = "",
        __task__: str | None = None,
        __metadata__: dict | None = None,
    ):
        self._configure_logger()
        messages = body.get("messages", [])
        question, prior_history = self._split_latest_user_turn(messages)

        task = (
            __task__
            or (__metadata__ or {}).get("task")
            or (body.get("metadata") or {}).get("task")
        )
        if task or (question.lstrip().startswith("### Task:") and "<chat_history>" in question):
            resp = await litellm.acompletion(
                model=self.valves.ORCHESTRATOR_MODEL,
                api_base=self.valves.ORCHESTRATOR_API_BASE,
                api_key=self.valves.ORCHESTRATOR_API_KEY or None,
                messages=messages,
                timeout=30,
                temperature=0.3,
            )
            return resp.choices[0].message.content or ""

        if not question:
            return "Please provide a literature question."

        invocation_id = str(uuid.uuid4())[:8]
        conversation_id = str(
            __chat_id__
            or (__metadata__ or {}).get("chat_id")
            or (body.get("metadata") or {}).get("chat_id")
            or "default"
        )
        self.logger.info("[%s] Pipe invoked | chat_id=%s | messages=%d", invocation_id, conversation_id, len(messages))

        async with ZoteroClient(self.valves.ZOTERO_API_BASE) as client:
            await self._emit(__event_emitter__, "Discovering Zotero collections...")
            catalog = await client.collection_catalog(
                max_items_per_collection=self.valves.CATALOG_ITEMS_PER_COLLECTION,
                include_subcollections=self.valves.INCLUDE_SUBCOLLECTIONS,
            )
            if not catalog:
                return "No Zotero collections were found. Check that Zotero Desktop is running and its Local API is enabled."

            catalog_by_key = {c["key"]: c for c in catalog if c.get("key")}
            previous = self._load_state(conversation_id)
            valid_prev_keys = [k for k in previous.get("collection_keys", []) if k in catalog_by_key]
            previous_scope = (
                {
                    "collection_keys": valid_prev_keys,
                    "collection_names": [catalog_by_key[k].get("name", k) for k in valid_prev_keys],
                    "include_subcollections": previous.get(
                        "include_subcollections", self.valves.INCLUDE_SUBCOLLECTIONS
                    ),
                }
                if valid_prev_keys
                else None
            )

            resolver = CollectionResolver(
                embedder=OllamaEmbedder(
                    self.valves.EMBEDDING_API_BASE,
                    self.valves.RESOLVER_EMBEDDING_MODEL,
                ),
                cache_file=self.valves.CATALOG_CACHE,
                min_similarity=self.valves.RESOLVER_MIN_SIMILARITY,
                min_margin=self.valves.RESOLVER_MIN_MARGIN,
                max_candidates=self.valves.RESOLVER_MAX_CANDIDATES,
            )
            ranked = await resolver.rank(question, catalog)
            if ranked.get("status") == "low" and not previous_scope:
                return (
                    "I could not find a sufficiently relevant Zotero collection for this question. "
                    "Please specify a research area or collection, or explicitly ask to search the wider library."
                )

            await self._emit(__event_emitter__, "Resolving the most relevant collections...")
            orchestrator = ScopeOrchestrator(
                client=client,
                model=self.valves.ORCHESTRATOR_MODEL,
                api_base=self.valves.ORCHESTRATOR_API_BASE,
                api_key=self.valves.ORCHESTRATOR_API_KEY,
                timeout=self.valves.ORCHESTRATOR_TIMEOUT,
                max_iterations=self.valves.MAX_TOOL_ITERATIONS,
            )
            decision = await orchestrator.decide(
                question=question,
                candidates=ranked.get("candidates", []),
                catalog=catalog,
                prior_history=prior_history,
                previous_scope=previous_scope,
            )

            if decision.get("action") != "query":
                return decision.get("clarification") or "Which Zotero collection or research area should I search?"

            selected_keys = [k for k in decision.get("collection_keys", []) if k in catalog_by_key]
            if not selected_keys:
                return "The collection resolver did not return a valid Zotero collection key. Please clarify the research area."

            default_sub = (
                previous_scope["include_subcollections"]
                if previous_scope
                else self.valves.INCLUDE_SUBCOLLECTIONS
            )
            include_sub = bool(decision.get("include_subcollections", default_sub))
            paperqa_question = (decision.get("standalone_question") or "").strip() or question

            self.logger.info(
                "[%s] Scope=%s | include_sub=%s | query=%r",
                invocation_id,
                selected_keys,
                include_sub,
                paperqa_question,
            )

            await self._emit(__event_emitter__, f"Synchronizing PDFs from {len(selected_keys)} collection(s)...")
            scope_hash = hashlib.sha1("_".join(sorted(selected_keys)).encode()).hexdigest()[:12]
            paper_dir = Path(self.valves.WORKING_DIRECTORY) / "zotero" / scope_hash
            index_dir = Path(self.valves.INDEX_DIRECTORY) / scope_hash

            synchronizer = ZoteroSynchronizer(
                client=client,
                storage_dir=self.valves.ZOTERO_STORAGE_DIR,
                linked_files_root=self.valves.ZOTERO_LINKED_FILES_ROOT,
                include_subcollections=include_sub,
            )
            sync_result = await synchronizer.sync(selected_keys, str(paper_dir))
            if sync_result["pdf_count"] == 0:
                return (
                    "The selected Zotero collection(s) contain no accessible PDF attachments. "
                    f"Manifest: {sync_result['manifest']}"
                )

        await self._emit(__event_emitter__, "Building or reusing the PaperQA2 index...")
        settings = build_settings(
            paper_directory=str(paper_dir),
            index_directory=str(index_dir),
            llm_model=self.valves.PAPERQA_LLM_MODEL,
            llm_api_base=self.valves.PAPERQA_LLM_API_BASE,
            llm_api_key=self.valves.PAPERQA_LLM_API_KEY,
            embedding_model=self.valves.EMBEDDING_MODEL,
            embedding_api_base=self.valves.EMBEDDING_API_BASE,
            embedding_api_key=self.valves.EMBEDDING_API_KEY,
            timeout=self.valves.PAPERQA_TIMEOUT,
            chunk_chars=self.valves.CHUNK_CHARS,
            chunk_overlap=self.valves.CHUNK_OVERLAP,
            evidence_k=self.valves.EVIDENCE_K,
            answer_max_sources=self.valves.ANSWER_MAX_SOURCES,
        )

        await self._emit(__event_emitter__, "Searching papers and evaluating evidence...")
        answer = await ask_literature(paperqa_question, settings)

        self._save_state(
            conversation_id,
            {
                "collection_keys": selected_keys,
                "include_subcollections": include_sub,
                "scope_hash": scope_hash,
            },
        )
        await self._emit(__event_emitter__, "Literature search complete.", done=True)

        scope_names = [catalog_by_key[k].get("name", k) for k in selected_keys]
        return (
            f"**Zotero scope:** {', '.join(scope_names)}\n\n"
            f"**PDFs indexed/available:** {sync_result['pdf_count']}\n\n"
            f"{answer}"
        )