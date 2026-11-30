"""
title: Zotero + PaperQA2 Literature Assistant
author: Local Literature RAG
version: 0.1.0
description: Query selected Zotero collections with PaperQA2; uses attached Zotero tools and semantic collection matching.
requirements: paper-qa>=5.0.0, litellm, httpx, numpy, pydantic
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import litellm
from pydantic import BaseModel, Field

from src.utils.collection_resolver import CollectionResolver, OllamaEmbedder
from src.utils.paperqa_engine import build_settings, ask_literature
from src.utils.zotero_client import ZoteroClient
from src.utils.zotero_sync import ZoteroSynchronizer


class Pipe:
    class Valves(BaseModel):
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

        # Orchestration LLM (OpenAI-compatible via LiteLLM)
        ORCHESTRATOR_MODEL: str = "deepseek/deepseek-chat"
        ORCHESTRATOR_API_BASE: str = "https://api.deepseek.com"
        ORCHESTRATOR_API_KEY: str = ""
        ORCHESTRATOR_TIMEOUT: int = Field(default=180, ge=10, le=900)
        MAX_TOOL_ITERATIONS: int = Field(default=5, ge=1, le=12)

        # PaperQA2 LLM
        PAPERQA_LLM_MODEL: str = "deepseek/deepseek-chat"
        PAPERQA_LLM_API_BASE: str = "https://api.deepseek.com"
        PAPERQA_LLM_API_KEY: str = ""
        PAPERQA_TIMEOUT: int = Field(default=300, ge=30, le=1800)

        # Embeddings
        EMBEDDING_MODEL: str = "ollama/nomic-embed-text"
        EMBEDDING_API_BASE: str = "http://ollama:11434"
        EMBEDDING_API_KEY: str = "ollama"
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

    async def _emit(self, emitter, description: str, done: bool = False):
        if emitter:
            await emitter({
                "type": "status",
                "data": {"description": description, "done": done},
            })

    @staticmethod
    def _latest_user_message(messages: list[dict]) -> str:
        for message in reversed(messages):
            if message.get("role") == "user":
                content = message.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    return " ".join(
                        x.get("text", "") for x in content if isinstance(x, dict)
                    )
        return ""

    def _conversation_id(self, body: dict, chat_id: str = "") -> str:
        metadata = body.get("metadata") or {}
        return str(chat_id or metadata.get("chat_id") or "default")

    def _state_path(self, conversation_id: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", conversation_id)[:100]
        return Path(self.valves.CONVERSATION_STATE_DIRECTORY) / f"{safe}.json"

    def _load_state(self, conversation_id: str) -> dict:
        path = self._state_path(conversation_id)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _save_state(self, conversation_id: str, state: dict):
        path = self._state_path(conversation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    async def _call_tool(self, tools: dict, name: str, arguments: dict) -> Any:
        entry = tools.get(name)
        if not entry:
            # Open WebUI prefixes names on collisions; resolve a unique suffix.
            matches = [(k, v) for k, v in tools.items() if k.endswith("_" + name)]
            if len(matches) == 1:
                entry = matches[0][1]
            else:
                raise RuntimeError(
                    f"Required Zotero tool '{name}' is not attached to this Pipe. "
                    "Attach the Zotero Local Library Tools Function in the model/chat settings."
                )
        return await entry["callable"](**arguments)

    async def _orchestrate(
            self, question: str, candidates: list[dict], history: list[dict], tools: dict
    ) -> dict:
        tool_specs = [v["spec"] for v in tools.values() if v.get("spec")]
        # Keep only Zotero tools; unrelated tools may have very large schemas.
        tool_specs = [
            s for s in tool_specs
            if str(s.get("name", "")).startswith("zotero_")
        ]
        system = (
            "You are a research-library scope selector. Select Zotero collections "
            "for the user's literature question. Use only collection keys supplied "
            "in the candidate list. You may call zotero_get_collection_items or "
            "zotero_list_collections to inspect candidates. Do not search the entire "
            "library unless the user explicitly requests it. Selecting a parent "
            "collection includes descendants when include_subcollections is true. "
            "If the question is ambiguous or no candidate fits, ask one concise "
            "clarification. When ready, return ONLY JSON with this schema: "
            '{"action":"query"|"clarify","collection_keys":["..."],'
            '"include_subcollections":true,"reason":"short rationale",'
            '"clarification":"question if action=clarify"}.'
        )
        messages = [{"role": "system", "content": system}]
        # Preserve a small amount of conversational context, excluding tool blobs.
        for item in history[-6:]:
            if item.get("role") in {"user", "assistant"} and isinstance(item.get("content"), str):
                messages.append({"role": item["role"], "content": item["content"][:5000]})
        messages.append({
            "role": "user",
            "content": (
                f"Question: {question}\n\nSemantic collection candidates:\n"
                f"{json.dumps(candidates, ensure_ascii=False)}\n\n"
                "Choose one or more relevant collections, or ask for clarification."
            ),
        })

        for _ in range(self.valves.MAX_TOOL_ITERATIONS):
            response = await litellm.acompletion(
                model=self.valves.ORCHESTRATOR_MODEL,
                api_base=self.valves.ORCHESTRATOR_API_BASE,
                api_key=self.valves.ORCHESTRATOR_API_KEY or None,
                timeout=self.valves.ORCHESTRATOR_TIMEOUT,
                messages=messages,
                tools=tool_specs or None,
                tool_choice="auto" if tool_specs else None,
                temperature=0,
            )
            message = response.choices[0].message
            calls = getattr(message, "tool_calls", None) or []
            if not calls:
                content = message.content or ""
                match = re.search(r"\{.*\}", content, flags=re.S)
                if match:
                    try:
                        return json.loads(match.group(0))
                    except json.JSONDecodeError:
                        pass
                return {"action": "clarify", "clarification": content or "Which collection should I search?"}

            messages.append(message.model_dump(exclude_none=True))
            for call in calls:
                name = call.function.name
                try:
                    args = json.loads(call.function.arguments or "{}")
                    result = await self._call_tool(tools, name, args)
                    tool_content = json.dumps(result, ensure_ascii=False, default=str)
                except Exception as exc:
                    tool_content = json.dumps({"error": str(exc)})
                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": tool_content[:30000],
                })
        return {"action": "clarify",
                "clarification": "I could not confidently settle the collection scope. Which Zotero collection should I use?"}

    async def pipe(
            self,
            body: dict,
            __tools__: dict = None,
            __event_emitter__=None,
            __chat_id__: str = "",
    ):
        tools = __tools__ or {}
        messages = body.get("messages", [])
        question = self._latest_user_message(messages)
        if not question:
            return "Please provide a literature question."

        await self._emit(__event_emitter__, "Discovering Zotero collections...")
        client = ZoteroClient(self.valves.ZOTERO_API_BASE)
        catalog = await client.collection_catalog(self.valves.CATALOG_ITEMS_PER_COLLECTION)
        if not catalog:
            return "No Zotero collections were found. Check that Zotero Desktop is running and its Local API is enabled."

        embedder = OllamaEmbedder(
            self.valves.EMBEDDING_API_BASE,
            self.valves.RESOLVER_EMBEDDING_MODEL,
        )
        resolver = CollectionResolver(
            embedder=embedder,
            cache_file=self.valves.CATALOG_CACHE,
            min_similarity=self.valves.RESOLVER_MIN_SIMILARITY,
            min_margin=self.valves.RESOLVER_MIN_MARGIN,
            max_candidates=self.valves.RESOLVER_MAX_CANDIDATES,
        )
        ranked = await resolver.rank(question, catalog)
        if ranked["status"] == "low":
            return (
                "I could not find a sufficiently relevant Zotero collection for this question. "
                "Please specify a research area or collection, or explicitly ask to search the wider library."
            )

        # Candidate records are restricted to keys actually returned by Zotero.
        candidate_keys = {x["key"] for x in ranked["candidates"]}
        conversation_id = self._conversation_id(body, __chat_id__)
        previous = self._load_state(conversation_id)
        previous_keys = previous.get("collection_keys", [])

        # Reuse prior scope for contextual follow-ups when it remains among the semantic candidates.
        if previous_keys and not any(
                x["score"] >= self.valves.RESOLVER_MIN_SIMILARITY
                for x in ranked["candidates"][:2]
        ):
            selected = [k for k in previous_keys if any(c["key"] == k for c in catalog)]
            decision = {
                "action": "query",
                "collection_keys": selected,
                "include_subcollections": self.valves.INCLUDE_SUBCOLLECTIONS,
                "reason": "Reusing the previous conversation scope for a follow-up.",
            }
        else:
            await self._emit(__event_emitter__, "Resolving the most relevant collections...")
            decision = await self._orchestrate(question, ranked["candidates"], messages, tools)

        if decision.get("action") != "query":
            return decision.get("clarification") or (
                "Which Zotero collection or research area should I search?"
            )

        selected_keys = [
            key for key in decision.get("collection_keys", [])
            if key in candidate_keys or any(c.get("key") == key for c in catalog)
        ]
        if not selected_keys:
            return "The collection resolver did not return a valid Zotero collection key. Please clarify the research area."

        include_subcollections = bool(
            decision.get("include_subcollections", self.valves.INCLUDE_SUBCOLLECTIONS)
        )
        await self._emit(
            __event_emitter__,
            f"Synchronizing PDFs from {len(selected_keys)} selected collection(s)...",
        )

        sync_root = Path(self.valves.WORKING_DIRECTORY) / "zotero"
        # Stable per-scope directory prevents mixing unrelated collection indexes.
        scope_id = "_".join(sorted(selected_keys))
        import hashlib
        scope_hash = hashlib.sha1(scope_id.encode()).hexdigest()[:12]
        paper_dir = sync_root / scope_hash
        index_dir = Path(self.valves.INDEX_DIRECTORY) / scope_hash

        synchronizer = ZoteroSynchronizer(
            client=client,
            storage_dir=self.valves.ZOTERO_STORAGE_DIR,
            linked_files_root=self.valves.ZOTERO_LINKED_FILES_ROOT,
            include_subcollections=include_subcollections,
        )
        sync_result = await synchronizer.sync(selected_keys, str(paper_dir))
        if sync_result["pdf_count"] == 0:
            return (
                "The selected Zotero collection(s) contain no accessible PDF attachments. "
                "Check the Zotero storage mount and linked-file configuration. "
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
        answer = await ask_literature(question, settings)

        self._save_state(conversation_id, {
            "collection_keys": selected_keys,
            "include_subcollections": include_subcollections,
            "scope_hash": scope_hash,
        })
        await self._emit(__event_emitter__, "Literature search complete.", done=True)

        scope_names = [
            c.get("name", c["key"]) for c in catalog if c.get("key") in selected_keys
        ]
        return (
            f"**Zotero scope:** {', '.join(scope_names)}\n\n"
            f"**PDFs indexed/available:** {sync_result['pdf_count']}\n\n"
            f"{answer}"
        )
