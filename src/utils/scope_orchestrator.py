from __future__ import annotations

import json
import logging
import re
from typing import Any

import litellm

from .zotero_client import ZoteroClient

logger = logging.getLogger(__name__)

_TOOL_SPECS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "zotero_list_collections",
            "description": "List all Zotero collections with their keys, names, and hierarchy paths.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "zotero_get_collection_items",
            "description": "Inspect item titles, years, and abstracts in a specific Zotero collection.",
            "parameters": {
                "type": "object",
                "properties": {
                    "collection_key": {"type": "string", "description": "Zotero collection key."},
                    "limit": {"type": "integer", "default": 25, "minimum": 1, "maximum": 100},
                    "include_subcollections": {"type": "boolean", "default": True},
                },
                "required": ["collection_key"],
            },
        },
    },
]

_SYSTEM_PROMPT = (
    "You are a research-library scope selector and query rewriter. "
    "Select Zotero collections for the user's literature question using only "
    "collection keys from the candidate list, the active previous scope, or tool outputs. "
    "You may call zotero_get_collection_items or zotero_list_collections to inspect candidates. "
    "Do not search the entire library unless the user explicitly requests it. "
    "Selecting a parent collection includes descendants when include_subcollections is true. "
    "For contextual follow-ups or clarification replies, reuse the active previous scope unless "
    "the user clearly switches topics, and rewrite 'standalone_question' into a complete, "
    "self-contained literature question so PaperQA2 can answer it without chat history. "
    "If ambiguous or no collection fits, ask one concise clarification. "
    "When ready, return ONLY JSON: "
    '{"action":"query"|"clarify","collection_keys":["..."],'
    '"include_subcollections":true,'
    '"standalone_question":"self-contained literature question",'
    '"reason":"short rationale",'
    '"clarification":"question if action=clarify"}.'
)


class ScopeOrchestrator:
    """Selects Zotero collection scope and rewrites follow-ups into standalone queries."""

    def __init__(
        self,
        client: ZoteroClient,
        model: str,
        api_base: str,
        api_key: str = "",
        timeout: int = 180,
        max_iterations: int = 5,
    ):
        self.client = client
        self.model = model
        self.api_base = api_base
        self.api_key = api_key or None
        self.timeout = timeout
        self.max_iterations = max_iterations

    async def _dispatch_tool(
        self,
        name: str,
        args: dict[str, Any],
        catalog: list[dict[str, Any]],
    ) -> Any:
        if name == "zotero_list_collections":
            return [
                {
                    "key": c["key"],
                    "name": c.get("name", ""),
                    "path": c.get("path", ""),
                    "item_count": len(c.get("items", [])),
                }
                for c in catalog
            ]

        if name == "zotero_get_collection_items":
            key = str(args.get("collection_key", "")).strip()
            limit = int(args.get("limit", 25))
            include_sub = bool(args.get("include_subcollections", True))
            raw = await self.client.collection_items(
                key, limit=limit, include_subcollections=include_sub
            )
            return [
                rec
                for item in raw
                if (rec := self.client._summarize_item(item)) is not None
            ]

        raise ValueError(f"Unknown internal tool: {name}")

    async def decide(
        self,
        question: str,
        candidates: list[dict[str, Any]],
        catalog: list[dict[str, Any]],
        prior_history: list[dict[str, str]],
        previous_scope: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        messages: list[dict[str, Any]] = [{"role": "system", "content": _SYSTEM_PROMPT}]
        for item in prior_history[-6:]:
            messages.append({"role": item["role"], "content": item["content"][:5000]})

        scope_block = (
            f"Active previous scope:\n{json.dumps(previous_scope, ensure_ascii=False)}\n\n"
            if previous_scope
            else ""
        )
        messages.append({
            "role": "user",
            "content": (
                f"Latest user message: {question}\n\n"
                f"{scope_block}"
                f"Semantic collection candidates:\n"
                f"{json.dumps(candidates, ensure_ascii=False)}\n\n"
                "Choose one or more relevant collections and produce a standalone_question, "
                "or ask for clarification."
            ),
        })

        for iteration in range(1, self.max_iterations + 1):
            response = await litellm.acompletion(
                model=self.model,
                api_base=self.api_base,
                api_key=self.api_key,
                timeout=self.timeout,
                messages=messages,
                tools=_TOOL_SPECS,
                tool_choice="auto",
                temperature=0,
            )

            message = response.choices[0].message
            calls = getattr(message, "tool_calls", None) or []

            if not calls:
                content = message.content or ""
                if match := re.search(r"\{.*\}", content, flags=re.S):
                    try:
                        return json.loads(match.group(0))
                    except json.JSONDecodeError:
                        logger.warning("Failed to parse orchestrator JSON response.")
                return {
                    "action": "clarify",
                    "clarification": content or "Which collection should I search?",
                }

            messages.append(message.model_dump(exclude_none=True))
            for call in calls:
                name = call.function.name
                logger.info("Orchestrator internal tool call (iter %d): %s", iteration, name)
                try:
                    args = json.loads(call.function.arguments or "{}")
                    result = await self._dispatch_tool(name, args, catalog)
                    tool_content = json.dumps(result, ensure_ascii=False, default=str)
                except Exception as exc:
                    logger.warning("Internal tool %s failed: %s", name, exc)
                    tool_content = json.dumps({"error": str(exc)})

                messages.append({
                    "role": "tool",
                    "tool_call_id": call.id,
                    "name": name,
                    "content": tool_content[:30000],
                })

        logger.warning("Orchestrator reached max_iterations (%d).", self.max_iterations)
        return {
            "action": "clarify",
            "clarification": (
                "I could not confidently settle the collection scope. "
                "Which Zotero collection should I use?"
            ),
        }