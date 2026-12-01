# DocForge MCP

**Local-first, evidence-grounded document automation.** DocForge combines
retrieved material from existing PDFs with the human-provided details that make
a document specific, then renders a cited Word draft for review.

The project is designed around the 90/10 workflow:

- **90% evidence:** retrieve and cite relevant pages from a private document
  corpus.
- **10% human context:** provide project- or client-specific inputs.

Documents remain editable `.docx` files; model output is validated structured
data, never generated Word XML.

## Architecture

```text
                         +-------------------------+
                         |     docforge CLI        |
                         | ingest / search /       |
                         | generate / setup-demo   |
                         +------------+------------+
                                      |
                                      v
                         +-------------------------+
                         | LangGraph Orchestrator  |
                         | plan -> retrieve ->     |
                         | draft -> audit/retry    |
                         +----+---------------+----+
                              |               |
                  query/pages |               | structured prompts
                              v               v
                 +------------------+  +----------------------+
                 | ColQwen2 /        |  | OpenAI-compatible    |
                 | ColPali Retriever |  | LLM                  |
                 +--------+---------+  | llama.cpp or vLLM    |
                          |            +----------------------+
                          v
                 +------------------+
                 | Qdrant           |
                 | multi-vector     |
                 | MaxSim search    |
                 +--------+---------+
                          ^
                          | page vectors + metadata
                 +--------+---------+
                 | PDF Indexer      |
                 | render PNG,      |
                 | extract text     |
                 +--------+---------+
                          ^
                          | PDFs
                 +--------+---------+
                 | Local corpus     |
                 +------------------+

       Human inputs + generated sections
                          |
                          v
                 +------------------+       +------------------+
                 | Pydantic schemas |------>| docxtpl +        |
                 | citation audit   |       | python-docx      |
                 +------------------+       +--------+---------+
                                                     |
                                                     v
                                           data/exports/*.docx
                                           AI fields highlighted
```

The same graph can use any compatible inference endpoint. The checked-in
[docker-compose.yml](./docker-compose.yml) is the local development profile:
Qdrant plus a llama.cpp OpenAI-compatible server. Production can replace the
inference container with vLLM without changing the OpenAI client contract.

## Hardware and deployment profiles

| Profile | Inference | GPU / memory | Suitable workload | Notes |
|---|---|---:|---|---|
| Development | llama.cpp server, CPU | CPU; system RAM sized for the selected quantized model | Local experiments, small batches, CLI development | The provided compose profile mounts a local GGUF. CPU generation and ColPali indexing can be slow. |
| Production | vLLM, OpenAI-compatible API | 48 GB VRAM | Concurrent generation and GPU-accelerated multimodal indexing | Validate model/context fit, concurrency, batching, and ColPali memory use against the chosen GPU and workload. |

These are deployment targets, not performance guarantees. Actual throughput and
capacity depend on the model, quantization, context length, batch size, storage,
and concurrent users. Keep model serving and Qdrant on private network
boundaries appropriate to your data classification.

## Quickstart

### Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/)
- Docker Engine with Docker Compose
- The `qwen2.5-3b-instruct-q4_k_m.gguf` file at
  `models/qwen2.5-3b-instruct-q4_k_m.gguf`
- For production, a vLLM-compatible GPU deployment; 48 GB VRAM is the target
  profile shown above

The GGUF file and ColQwen2 weights are not bundled with the repository. Obtain
model files from their respective providers and comply with their licenses.

### Install and start services

```bash
uv sync
cp .env.example .env
docker compose up -d
```

The defaults expose Qdrant at `http://localhost:6333` (gRPC `6334`) and the
OpenAI-compatible llama.cpp endpoint at `http://localhost:8080/v1` (mapped to
port `8000` inside the container). Adjust
`DOCFORGE_` variables in `.env` for a different endpoint, device, model, or
collection.

### Index and search

```bash
uv run docforge ingest data/corpus/sample_report.pdf
uv run docforge search "visual document retrieval benchmarks" --top-k 3
```

Ingestion renders PDF pages into `data/processed_pages/`, extracts fallback
text, and upserts page vectors and metadata to Qdrant. Re-indexing a file uses
deterministic page IDs.

### Generate a demo proposal

```bash
uv run docforge setup-demo
uv run docforge generate \
  --template technical_proposal.docx \
  --output acme_proposal \
  --input "client_name=Acme Corp" \
  --input "project_title=Enterprise Multimodal RAG Deployment"
```

The workflow fills remaining template fields from retrieved evidence, checks
citations, and exports `data/exports/acme_proposal.docx`. AI-generated fields
are highlighted for human review. Review sources and content before external
distribution.

Run the MCP server over standard input/output for an MCP-compatible client:

```bash
uv run python -m src.mcp_server.server
```

It exposes corpus search, visual page inspection, template listing/rendering,
and the read-only `templates://catalog` resource.

## Add a business domain

There is not a dynamic plugin loader today. A domain is added as a small,
explicit Python package following the existing technical-proposal convention:

1. Create `src/domains/<domain_name>/` and add a `schema.py`.
2. Define strict Pydantic v2 `BaseModel` contracts with required fields,
   meaningful constraints, and `ConfigDict(extra="forbid", strict=True)`.
3. Add a `create_sample_<domain>_template()` helper that writes a `.docx` into
   `data/templates/`. Template variables should match schema field names.
4. Add tests for invalid contract data, required Jinja variables, and rendering
   representative nested/list fields through `DocxTemplateEngine`.
5. Use the existing generic `docforge generate --template ... --input key=value`
   command and `DocumentOrchestrator`; add a dedicated CLI command only when the
   domain requires behavior that cannot be expressed as template inputs.

For example, see
[src/domains/technical_proposal/schema.py](./src/domains/technical_proposal/schema.py)
and [tests/test_technical_proposal_schema.py](./tests/test_technical_proposal_schema.py).

## Evaluation

`DocumentEvaluationBenchmark` writes a machine-readable report to
`data/exports/benchmark_report.json`. It reports:

- **Template completeness:** required sections containing non-empty text.
- **Citation grounding:** citations whose filename and page match a supplied
  indexed-page record.
- **Fact recall:** deterministic, normalized phrase coverage against expected
  facts.
- **Faithfulness:** structured local-LLM judge score from `0.0` to `1.0` for
  support by cited page text.

Example report shape (illustrative values only; not a measured project
benchmark):

```json
{
  "template_completeness_rate": 0.95,
  "citation_grounding_rate": 0.92,
  "fact_recall_score": 0.88,
  "faithfulness_score": 0.90,
  "evaluated_section_count": 20
}
```

For a real score, run the benchmark on a labeled evaluation set with recorded
expected facts and the matching indexed page metadata. The faithfulness score
is an automated judge result, not a substitute for human review.

## Development and tests

```bash
uv run ruff check .
uv run pytest -m "not integration"
```

Integration tests require the local inference endpoint, Qdrant, model assets,
and sample corpus to be available:

```bash
uv run pytest -m integration
```

To stop the development services:

```bash
docker compose down
```
