from __future__ import annotations

from pathlib import Path
from paperqa import Settings
from paperqa.settings import AgentSettings, IndexSettings, ParsingSettings
from paperqa.agents.main import agent_query


def build_settings(
    paper_directory: str,
    index_directory: str,
    llm_model: str,
    llm_api_base: str,
    llm_api_key: str,
    embedding_model: str,
    embedding_api_base: str,
    embedding_api_key: str,
    timeout: int = 180,
    chunk_chars: int = 3000,
    chunk_overlap: int = 200,
    evidence_k: int = 10,
    answer_max_sources: int = 8,
) -> Settings:
    llm_config = {
        "model_list": [{
            "model_name": llm_model,
            "litellm_params": {
                "model": llm_model,
                "api_base": llm_api_base,
                "api_key": llm_api_key or "no-key",
                "timeout": timeout,
            },
        }]
    }
    embedding_config = {
        "kwargs": {
            "api_base": embedding_api_base,
            "api_key": embedding_api_key,
        }
    }
    return Settings(
        verbosity=1,
        llm=llm_model,
        llm_config=llm_config,
        summary_llm=llm_model,
        summary_llm_config=llm_config,
        embedding=embedding_model,
        embedding_config=embedding_config,
        parsing=ParsingSettings(
            use_doc_details=False,
            multimodal=False,
            reader_config={
                "chunk_chars": chunk_chars,
                "overlap": chunk_overlap,
            },
        ),
        answer={
            "evidence_k": evidence_k,
            "answer_max_sources": answer_max_sources,
        },
        agent=AgentSettings(
            agent_llm=llm_model,
            agent_llm_config=llm_config,
            index=IndexSettings(
                paper_directory=Path(paper_directory),
                index_directory=Path(index_directory),
                concurrency=1,
                sync_with_paper_directory=True,
            ),
            rebuild_index=True,
            timeout=600.0,
            search_count=8,
        ),
    )


async def ask_literature(question: str, settings: Settings) -> str:
    response = await agent_query(query=question, settings=settings)
    return response.session.formatted_answer or response.session.answer
