from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from docx import Document
from pydantic import BaseModel
from typer.testing import CliRunner

import src.cli as cli_module
from src.agent.state import GeneratedSection, PageCitation
from src.config import Settings
from src.evaluation.benchmark import (
    DocumentEvaluationBenchmark,
    DocumentGenerationResult,
    EvaluatedSection,
    FaithfulnessJudgment,
    SourceCitation,
)
from src.ingestion.models import DocumentPageMetadata

cli_runner = CliRunner()


class MockCompletions:
    def __init__(self, judgment: FaithfulnessJudgment) -> None:
        self.judgment = judgment
        self.response_format: type[BaseModel] | None = None
        self.messages: list[dict[str, str]] = []
        self.calls = 0

    def parse(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        response_format: type[BaseModel],
    ) -> SimpleNamespace:
        self.messages = messages
        self.response_format = response_format
        self.calls += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(parsed=self.judgment),
                )
            ]
        )


class MockOpenAI:
    def __init__(self, judgment: FaithfulnessJudgment) -> None:
        self.completions = MockCompletions(judgment)
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=self.completions),
        )


def _benchmark(
    tmp_path: Path,
    judgment: FaithfulnessJudgment,
) -> tuple[DocumentEvaluationBenchmark, MockOpenAI]:
    client = MockOpenAI(judgment)
    benchmark = DocumentEvaluationBenchmark(
        settings=Settings(exports_dir=tmp_path / "exports"),
        openai_client=client,  # type: ignore[arg-type]
    )
    return benchmark, client


def _indexed_page(
    filename: str = "architecture.pdf",
    page_number: int = 5,
    text: str = "The system uses Qdrant for vector retrieval.",
) -> DocumentPageMetadata:
    return DocumentPageMetadata(
        image_path=Path(
            f"data/processed_pages/{Path(filename).stem}/page_{page_number:04d}.png"
        ),
        source_filename=filename,
        page_number=page_number,
        fallback_text=text,
    )


def test_benchmark_checks_citations_facts_and_mocked_faithfulness(
    tmp_path: Path,
) -> None:
    benchmark, client = _benchmark(
        tmp_path,
        FaithfulnessJudgment(
            score=0.87,
            rationale="The retrieval statement is supported by the indexed page.",
        ),
    )
    generated_result = DocumentGenerationResult(
        required_sections=["technical_architecture"],
        generated_sections={
            "technical_architecture": EvaluatedSection(
                text="The system uses Qdrant for vector retrieval.",
                source_citations=[
                    SourceCitation(
                        source_filename="architecture.pdf",
                        page_number=5,
                    ),
                    SourceCitation(source_filename="missing.pdf", page_number=99),
                ],
            )
        },
    )

    report = benchmark.evaluate(
        document_result=generated_result,
        expected_facts={
            "technical_architecture": [
                "Qdrant for vector retrieval",
                "GPU-only processing",
            ]
        },
        retrieved_corpus_pages=[_indexed_page()],
    )

    field_result = report.field_results[0]
    assert report.template_completeness_rate == 1.0
    assert report.citation_grounding_rate == 0.5
    assert report.fact_recall_score == 0.5
    assert report.faithfulness_score == 0.87
    assert field_result.citation_grounding_rate == 0.5
    assert "missing.pdf, p.99" in field_result.warnings[0]
    assert client.completions.calls == 1
    assert client.completions.response_format is FaithfulnessJudgment
    assert "architecture.pdf" in client.completions.messages[1]["content"]
    assert "Qdrant for vector retrieval" in client.completions.messages[1]["content"]

    report_path = tmp_path / "exports" / "benchmark_report.json"
    assert report_path.is_file()
    assert '"faithfulness_score": 0.87' in report_path.read_text(encoding="utf-8")


def test_benchmark_does_not_send_unindexed_citations_as_judge_evidence(
    tmp_path: Path,
) -> None:
    benchmark, client = _benchmark(
        tmp_path,
        FaithfulnessJudgment(
            score=0.99,
            rationale="The judge score is overridden without valid citations.",
        ),
    )
    generated_result = DocumentGenerationResult(
        required_sections=["summary"],
        generated_sections={
            "summary": EvaluatedSection(
                text="Unsupported claim.",
                source_citations=[
                    SourceCitation(source_filename="unknown.pdf", page_number=1)
                ],
            )
        },
    )

    report = benchmark.evaluate(generated_result, {}, [_indexed_page()])

    assert report.citation_grounding_rate == 0.0
    assert report.faithfulness_score == 0.0
    assert (
        "No valid cited corpus pages" in report.field_results[0].faithfulness_rationale
    )
    assert "unknown.pdf" not in client.completions.messages[1]["content"]


def test_benchmark_returns_zero_completeness_for_empty_required_output(
    tmp_path: Path,
) -> None:
    benchmark, client = _benchmark(
        tmp_path,
        FaithfulnessJudgment(score=1.0, rationale="Unused judge response."),
    )
    generated_result = DocumentGenerationResult(
        required_sections=["executive_summary"],
        generated_sections={
            "executive_summary": EvaluatedSection(text="  "),
        },
    )

    report = benchmark.evaluate(generated_result, {}, [])

    assert report.template_completeness_rate == 0.0
    assert report.field_results[0].drafted is False
    assert client.completions.calls == 0


def test_cli_search_uses_retriever_and_prints_scores(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MockRetriever:
        def __init__(self, settings: Settings) -> None:
            self.closed = False
            self.client = self

        def search(self, query: str, top_k: int) -> list[Any]:
            assert query == "deployment architecture"
            assert top_k == 1
            return [
                SimpleNamespace(
                    similarity_score=0.92345,
                    metadata=SimpleNamespace(
                        source_filename="architecture.pdf",
                        page_number=5,
                        fallback_text="Qdrant vector retrieval.",
                    ),
                )
            ]

        def close(self) -> None:
            self.closed = True

    retriever = MockRetriever(Settings())
    monkeypatch.setattr(cli_module, "get_settings", lambda: Settings())
    monkeypatch.setattr(cli_module, "MultimodalRetriever", lambda settings: retriever)

    result = cli_runner.invoke(
        cli_module.app,
        ["search", "deployment architecture", "--top-k", "1"],
    )

    assert result.exit_code == 0
    assert "architecture.pdf" in result.output
    assert "0.9234" in result.output
    assert "Qdrant vector retrieval." in result.output
    assert retriever.closed


def test_cli_generate_passes_repeated_key_value_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class MockClient:
        def close(self) -> None:
            return None

    class MockOrchestrator:
        def __init__(self, settings: Settings) -> None:
            self.retriever = SimpleNamespace(client=MockClient())
            self.openai_client = MockClient()
            self.input_state: dict[str, Any] | None = None

        def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
            self.input_state = state
            return {
                **state,
                "generated_sections": {
                    "executive_summary": GeneratedSection(
                        text="Grounded proposal summary.",
                        source_citations=[
                            PageCitation(
                                source_filename="source.pdf",
                                page_number=3,
                                image_path=Path("data/page-3.png"),
                                score=0.91,
                            )
                        ],
                    )
                },
                "final_export_path": "data/exports/proposal.docx",
            }

    orchestrator = MockOrchestrator(Settings())
    monkeypatch.setattr(cli_module, "get_settings", lambda: Settings())
    monkeypatch.setattr(
        cli_module,
        "DocumentOrchestrator",
        lambda settings: orchestrator,
    )

    result = cli_runner.invoke(
        cli_module.app,
        [
            "generate",
            "--template",
            "proposal.docx",
            "--output",
            "proposal",
            "--input",
            "client_name=Acme Corp",
            "--input",
            "project_title=Multimodal Search",
        ],
    )

    assert result.exit_code == 0
    assert orchestrator.input_state is not None
    assert orchestrator.input_state["user_inputs"] == {
        "client_name": "Acme Corp",
        "project_title": "Multimodal Search",
    }
    assert "executive_summary" in result.output
    assert "source.pdf, p.3" in result.output
    assert "data/exports/proposal.docx" in result.output


def test_cli_setup_demo_creates_template(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(templates_dir=tmp_path / "templates")
    monkeypatch.setattr(cli_module, "get_settings", lambda: settings)

    result = cli_runner.invoke(cli_module.app, ["setup-demo"])

    assert result.exit_code == 0
    assert (settings.templates_dir / "technical_proposal.docx").is_file()
    assert "Created demo template" in result.output
    assert Document(settings.templates_dir / "technical_proposal.docx").paragraphs
