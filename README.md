
# Zotero + PaperQA2 Literature Assistant

Self-contained literature assistant for [Open WebUI](https://github.com/open-webui/open-webui). Given a literature question, it semantically matches relevant Zotero collections, synchronizes matching PDFs into an isolated scope directory, indexes them with [PaperQA2](https://github.com/Future-House/paper-qa), and returns a source-backed answer with citations.

## How It Works

1. **Semantic Collection Matching (`CollectionResolver`)**: Embeds collection metadata (name, full hierarchy path, item titles, years, tags, and abstracts) and the user's question via Ollama, ranking collections by cosine similarity.
2. **Agentic Scope Selection & Query Rewriting (`ScopeOrchestrator`)**: Uses an LLM (via LiteLLM) with internal Zotero inspection calls to confirm the collection scope, ask clarifying questions when ambiguous, and rewrite follow-ups into standalone queries.
3. **Incremental PDF Synchronization (`ZoteroSynchronizer`)**: Expands selected collections (and optional subcollections), resolves stored or linked PDFs, copies new or changed files into a per-scope directory, prunes stale PDFs, and writes a manifest.
4. **Evidence-Backed Synthesis (`PaperQA2`)**: Builds or reuses a per-scope index, retrieves and reranks passages, and produces a cited response.

## Architecture

```text
Open WebUI Pipe (src/pipe/literature_assistant.py)
 ├── CollectionResolver      Semantic collection ranking & embedding cache (Ollama)
 ├── ScopeOrchestrator       LLM scope selector & standalone query rewriter (LiteLLM)
 ├── ZoteroClient            Read-only async client for Zotero Desktop Local API
 ├── ZoteroSynchronizer      Scope PDF sync, stale file pruning & manifest writer
 └── PaperQA2 Engine         Per-scope indexing & evidence-backed Q&A

```

## Project Structure

| Path | Purpose |
| --- | --- |
| `src/pipe/literature_assistant.py` | Main Open WebUI pipe function (`Pipe`) |
| `src/tools/zotero_tools.py` | Standalone Open WebUI tools for ad-hoc Zotero discovery |
| `src/utils/zotero_client.py` | Read-only async client & hierarchy traversal for Zotero Local API |
| `src/utils/collection_resolver.py` | Cosine-similarity collection ranking with disk embedding cache |
| `src/utils/scope_orchestrator.py` | Agentic collection selection & follow-up query rewriting |
| `src/utils/zotero_sync.py` | PDF copy, deduplication, stale pruning & `zotero_manifest.json` |
| `src/utils/paperqa_engine.py` | PaperQA2 `Settings` builder and literature query runner |

## Prerequisites

* **Docker & Docker Compose** (with NVIDIA GPU support recommended for Ollama embeddings)
* **[Zotero Desktop](https://www.zotero.org/)** running locally with Local API access enabled
* **API credentials** for your orchestration and PaperQA2 LLM(s) (e.g., [DeepSeek](https://platform.deepseek.com/) or another LiteLLM-supported provider)

## Zotero Setup

1. Open **Zotero Desktop**.
2. Go to **Settings → Advanced** and enable **"Allow other applications on this computer to communicate with Zotero"**.
3. Keep Zotero Desktop running while querying the assistant.

> If the Local API is disabled or blocked, Zotero returns `403` and the assistant prompts you to enable it.

## Environment Variables

Copy `.env.example` to `.env` and set your environment values:

| Variable | Description |
| --- | --- |
| `HF_TOKEN` | Hugging Face token for model/tokenizer downloads and caching |
| `DATA_HOST_PATH` | Host path for persistent `paperqa-index` and `state` directories |
| `LITERATURE_HOST_PATH` | Host path for the `literature` working directory |
| `ENABLE_VALVE_ENCRYPTION` | Encrypt valve values at rest in Open WebUI (`true` / `false`) |
| `ZOTERO_STORAGE_HOST_PATH` | Host path to Zotero's `storage` folder (mounted read-only) |

## Running the Stack

```bash
# 1. Create the shared Ollama volume (declared external)
docker volume create ollama_shared

# 2. Configure environment variables
cp .env.example .env
# Edit .env with your paths, tokens, and encryption settings

# 3. Start containers
docker compose up -d --build

# 4. Pull the embedding model
docker exec -it ollama ollama pull nomic-embed-text

```

## Adding the Literature Assistant via URL

You can register `literature_assistant.py` in Open WebUI directly from a URL instead of pasting the file manually:

1. **Host the raw Python file over HTTP/HTTPS** (for example, push to GitHub and use the **Raw** file URL, such as `https://raw.githubusercontent.com/<user>/<repo>/<branch>/src/pipe/literature_assistant.py`, or serve it from an internal/local static file URL reachable by Open WebUI).
2. **Import in Open WebUI**:
* Open Open WebUI (default: `http://localhost:3001`) as an **Admin**.
* Navigate to **Admin Panel → Functions** (or **Workspace → Functions** depending on your Open WebUI version).
* Click **+ Import from URL** / **Add Function** (URL import option), paste the direct raw `.py` URL, and import.


3. **Save & Configure Valves**:
* Open the imported function, verify its code and `requirements:` header, and **Save** so Open WebUI installs dependencies.
* Open the function's **Valves** settings and enter your API keys, endpoints, and paths (or optionally import `src/tools/zotero_tools.py` via URL under **Tools** if you also want standalone Zotero tools).
* Enable the function toggle so it appears in your model/chat selector.



> **Note on relative imports (`src.utils.*`):** Because `literature_assistant.py` imports from `src.utils.*`, ensure your repository's `src` directory is accessible on `PYTHONPATH` inside the Open WebUI container (e.g., bind-mounted into the container) when importing via URL. If you use a private GitHub repository, use a raw URL with an appropriate token or serve the file from a local/internal URL accessible to the container.

## Configuration (Valves)

Key configurable valves on the pipe:

| Valve | Default | Description |
| --- | --- | --- |
| `ZOTERO_API_BASE` | `http://host.docker.internal:23119/api/` | Zotero Local API base URL |
| `ORCHESTRATOR_MODEL` | `deepseek/deepseek-chat` | LLM used for scope selection and query rewriting |
| `PAPERQA_LLM_MODEL` | `deepseek/deepseek-chat` | LLM used by PaperQA2 for synthesis |
| `EMBEDDING_MODEL` | `ollama/nomic-embed-text` | Embedding model served via Ollama |
| `RESOLVER_MIN_SIMILARITY` | `0.35` | Minimum cosine similarity threshold for collection matching |
| `RESOLVER_MIN_MARGIN` | `0.035` | Score margin used to disambiguate top candidate collections |
| `CHUNK_CHARS` / `CHUNK_OVERLAP` | `3000` / `200` | Document chunk size and overlap (in characters) |
| `EVIDENCE_K` | `10` | Number of evidence passages retrieved per query |
| `ANSWER_MAX_SOURCES` | `8` | Maximum number of cited sources included in the answer |

## Notes

* **Read-only Zotero access:** Zotero items and attachments are never modified; PDFs are copied into per-scope working folders.
* **Embedding cache:** Collection embeddings are cached at `/data/state/collection_embeddings.json` and invalidated automatically when collection text or the embedding model changes.
* **Conversation state:** Per-chat collection scope is stored in `/data/state/conversations` so follow-up turns stay grounded in the active scope unless the topic shifts.
