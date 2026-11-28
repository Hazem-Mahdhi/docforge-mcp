# Project Instructions: docforge-mcp

## 1. Mission & Architecture
`docforge-mcp` is a local-first, production-grade AI document automation platform designed for enterprise teams (20+ users) operating under strict data privacy constraints.
It solves the "90/10 document workflow": generating multi-page corporate documents (`.docx`) by combining 90% structured extraction from existing complex PDFs/DOCX with 10% new user inputs.

Core stack (do not deviate):
- **Inference:** OpenAI-compatible HTTP endpoint (`llama.cpp` server on CPU during dev, `vLLM` on GPU in production). Never hardcode Ollama-specific APIs.
- **Multimodal RAG:** `colpali-engine` (`vidore/colqwen2-v1.0`) for visual page indexing + `Qdrant` using multi-vector `MaxSim` late interaction.
- **Tooling Layer:** Official `mcp` Python SDK (`FastMCP`) exposing atomic tools (page inspection, corpus retrieval, deterministic `.docx` template rendering).
- **Document Rendering:** `docxtpl` + `python-docx` driven by strict `Pydantic v2` schemas (Structured Outputs). Never ask the LLM to output raw XML or full `.docx` files.
- **Orchestration:** `LangGraph` stateful workflow with section-by-section generation, source citations, and human-in-the-loop draft highlighting.

## 2. Coding Standards (Strict)
- **Language:** 100% English for all code, variable names, docstrings, comments, tests, and documentation.
- **Typing:** Strict Python 3.11+ type annotations on every function signature (`list[str]`, `dict[str, Any]`). No `Any` unless strictly required.
- **Validation:** Use `pydantic` v2 (`BaseModel`, `Field`) and `pydantic-settings` for all configuration and data contracts.
- **Modularity:** Keep components decoupled. No throwaway prototype scripts; write production-ready modules directly under `src/`.
- **Error Handling:** Raise explicit, informative domain exceptions; never silently swallow errors.
- **Tooling:** Format and lint with `ruff`. Write unit/integration tests with `pytest`.

## 3. Target Directory Layout
- `src/config.py`: Central typed settings.
- `src/ingestion/`: ColPali visual page indexer (`indexer.py`) and Qdrant MaxSim retriever (`retriever.py`).
- `src/mcp_server/`: FastMCP server (`server.py`) and deterministic Word template engine (`docx_engine.py`).
- `src/agent/`: Pydantic domain schemas (`schemas.py`) and LangGraph workflow (`graph.py`).
- `src/evaluation/`: Ground-truth faithfulness and citation accuracy benchmark (`benchmark.py`).
