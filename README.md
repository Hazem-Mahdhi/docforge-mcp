# DocForge MCP

DocForge MCP is a local-first document automation platform. Its target
architecture combines structured extraction from existing documents with
user-provided information to generate cited, editable corporate documents.

## Architecture

- **Local infrastructure:** [docker-compose.yml](./docker-compose.yml) runs
  Qdrant v1.12.5 for vector storage and a llama.cpp server exposing an
  OpenAI-compatible API.
- **Inference configuration:** [src/config.py](./src/config.py) uses
  `pydantic-settings` to load typed settings from environment variables or
  `.env`. The OpenAI client connects to that configured local endpoint.
- **Document ingestion and retrieval:** ColQwen2 visual page indexing and
  Qdrant MaxSim retrieval.
- **MCP tools:** [src/mcp_server/server.py](./src/mcp_server/server.py) exposes
  corpus search, visual page inspection, Word template listing and rendering,
  plus the `templates://catalog` resource.
- **Document generation:** [src/mcp_server/docx_engine.py](./src/mcp_server/docx_engine.py)
  renders deterministic Word templates and can highlight AI-generated fields
  for human review.
- **Document orchestration:** [src/agent/graph.py](./src/agent/graph.py) plans
  template fields, retrieves evidence, drafts sections with structured outputs,
  audits inline citations, and renders review-ready documents.

## Prerequisites

- Python 3.11 or newer
- [uv](https://docs.astral.sh/uv/)
- Docker Engine with the Docker Compose plugin
- The `qwen2.5-3b-instruct-q4_k_m.gguf` model file, placed at
  `models/qwen2.5-3b-instruct-q4_k_m.gguf`

The model file is not included in this repository. Ensure you have the right
to use the model and have placed it at the path above before starting the
inference service.

## Setup and run

Install the project and development dependencies:

```bash
uv sync
cp .env.example .env
```

Start Qdrant and the local LLM server:

```bash
docker compose up -d
```

Qdrant is available at `http://localhost:6333` (gRPC at port `6334`). The
OpenAI-compatible inference API is available at `http://localhost:8000/v1`.
The default settings can be overridden with the corresponding
`DOCFORGE_`-prefixed variables in `.env`.

Stop the infrastructure when finished:

```bash
docker compose down
```

Run the MCP server over standard input/output for an MCP-compatible client:

```bash
uv run python -m src.mcp_server.server
```

## Tests

Run the local inference contract test after the model and services are ready:

```bash
uv run pytest -m integration
```

The test calls `OpenAI().beta.chat.completions.parse` against the configured
local endpoint and validates its response against a Pydantic model. It requires
the llama.cpp server to be reachable and does not run as an offline unit test.
To run tests while excluding integration tests:

```bash
uv run pytest -m "not integration"
```
