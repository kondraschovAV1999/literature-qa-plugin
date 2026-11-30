"""
title: Literature Assistant
author: Your Name
version: 0.3.0
"""

from pathlib import Path
from pydantic import BaseModel, Field

from paperqa import Settings
from paperqa.agents.main import agent_query
from paperqa.settings import AgentSettings, IndexSettings, ParsingSettings

import litellm
from lmi import LiteLLMModel

import litellm
from lmi import LiteLLMModel

if not hasattr(LiteLLMModel, "get_router"):

    def _get_router(self):
        if getattr(self, "router", None) is not None:
            return self.router

        config = self.config or {}

        router_kwargs = config.get("router_kwargs", {}).copy()

        router = litellm.Router(
            model_list=config.get("model_list")
            or [
                {
                    "model_name": self.name,
                    "litellm_params": {
                        "model": self.name,
                    },
                }
            ],
            fallbacks=config.get("fallbacks", []),
            **router_kwargs,
        )

        self.router = router
        return router

    LiteLLMModel.get_router = _get_router


class Tools:
    class Valves(BaseModel):
        PAPER_DIRECTORY: str = Field(
            default="/data/literature",
            description="Directory containing scientific papers",
        )
        INDEX_DIRECTORY: str = Field(
            default="/data/paperqa-index",
            description="Persistent PaperQA2 index directory",
        )

        # LLM configuration
        LLM_MODEL: str = Field(
            default="deepseek/deepseek-v4-pro",
            description="LiteLLM generation model identifier",
        )
        LLM_API_BASE: str = Field(
            default="https://api.deepseek.com",
            description="LLM provider API endpoint; leave empty for provider default",
        )
        LLM_API_KEY: str = Field(
            default="",
            description="LLM provider API key",
        )
        LLM_TIMEOUT: int = Field(
            default=180,
            description="LLM request timeout in seconds",
        )

        # Embedding configuration
        EMBEDDING_MODEL: str = Field(
            default="ollama/nomic-embed-text",
            description="LiteLLM embedding model identifier",
        )
        EMBEDDING_API_BASE: str = Field(
            default="http://ollama:11434",
            description="Embedding provider API endpoint",
        )
        EMBEDDING_API_KEY: str = Field(
            default="ollama",
            description="Embedding provider API key",
        )
        EMBEDDING_TIMEOUT: int = Field(
            default=60,
            description="Embedding request timeout in seconds",
        )

    def __init__(self):
        self.valves = self.Valves()

    def _build_provider_config(
        self,
        model: str,
        api_base: str,
        api_key: str,
        timeout: int,
    ):
        """Build a LiteLLM model configuration."""

        params = {
            "model": model,
            "timeout": timeout,
        }

        if api_base:
            params["api_base"] = api_base

        if api_key:
            params["api_key"] = api_key

        # DeepSeek: disable thinking mode to support tool_choice.
        if model.startswith("deepseek/"):
            params["extra_body"] = {"thinking": {"type": "disabled"}}

        return {
            "model_list": [
                {
                    "model_name": model,
                    "litellm_params": params,
                }
            ]
        }

    def _build_settings(self) -> Settings:
        llm_config = self._build_provider_config(
            model=self.valves.LLM_MODEL,
            api_base=self.valves.LLM_API_BASE,
            api_key=self.valves.LLM_API_KEY,
            timeout=self.valves.LLM_TIMEOUT,
        )

        embedding_config = self._build_provider_config(
            model=self.valves.EMBEDDING_MODEL,
            api_base=self.valves.EMBEDDING_API_BASE,
            api_key=self.valves.EMBEDDING_API_KEY,
            timeout=self.valves.EMBEDDING_TIMEOUT,
        )

        return Settings(
            verbosity=2,
            llm=self.valves.LLM_MODEL,
            llm_config=llm_config,
            summary_llm=self.valves.LLM_MODEL,
            summary_llm_config=llm_config,
            embedding=self.valves.EMBEDDING_MODEL,
            embedding_config=embedding_config,
            parsing=ParsingSettings(
                use_doc_details=False,
                multimodal=False,
                reader_config={
                    "chunk_chars": 1500,
                    "overlap": 150,
                },
            ),
            agent=AgentSettings(
                agent_llm=self.valves.LLM_MODEL,
                agent_llm_config=llm_config,
                index=IndexSettings(
                    paper_directory=Path(self.valves.PAPER_DIRECTORY),
                    index_directory=Path(self.valves.INDEX_DIRECTORY),
                    concurrency=1,
                ),
            ),
        )

    async def ask_literature(
        self,
        question: str,
        __event_emitter__=None,
    ) -> str:
        """
        Search and synthesize evidence with citations from the user's local scientific PDF library using PaperQA2.

        Use this tool when the user asks for evidence, findings, definitions, methods, datasets, or citations from their saved papers or literature directory.
        Do NOT use this tool for general knowledge, coding help, Docker/system configuration, or casual conversation.

        :param question: A clear, specific research question to answer from the papers.
        """
        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": "Searching literature with PaperQA2...",
                        "done": False,
                    },
                }
            )

        settings = self._build_settings()
        response = await agent_query(query=question, settings=settings)

        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": "Literature search complete.",
                        "done": True,
                    },
                }
            )

        return response.session.formatted_answer
