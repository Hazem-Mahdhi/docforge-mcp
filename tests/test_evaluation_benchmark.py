from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel, ValidationError

from src.config import Settings
from src.evaluation.benchmark import (
    BenchmarkReport,
    DocumentEvaluationBenchmark,
    DocumentGenerationResult,
    EvaluatedSection,
    FaithfulnessJudgment,
    SourceCitation,
)
from src.ingestion.models import DocumentPageMetadata


class FakeCompletions:
    def __init__(self, judgments: list[FaithfulnessJudgment]) -> None:
        self.judgments = judgments
        self.call_count = 0
        self.calls: list[dict[str, Any]] = []
        self.response_formats: list[type[BaseModel]] = []

    def parse(
        self,
        *,
        model: str,
        messages: list[dict[str, str]],
        response_format: type[BaseModel],
    ) -> SimpleNamespace:
        self.calls.append({"model": model, "messages": messages})
        self.response_formats.append(response_format)
        judgment = self.judgments[self.call_count]
        self.call_count += 1
        return SimpleNamespace(
            choices=[
                SimpleNamespace(message=SimpleNamespace(parsed=judgment)),
            ]
        )


class FakeOpenAI:
    def __init__(self, judgments: list[FaithfulnessJudgment]) -> None:
        self.completions = FakeCompletions(judgments)
        self.beta = SimpleNamespace(
            chat=SimpleNamespace(completions=self.completions),
        )


def _create_page(
    filename: str = "source.pdf",
    page_number: int = 2,
    text: str = "Retrieval latency measured 42 milliseconds.",
) -> DocumentPageMetadata:
    return DocumentPageMetadata(
        image_path=Path(
            f"data/processed_pages/{Path(filename).stem}/page_{page_number:04d}.png"
        ),
        source_filename=filename,
        page_number=page_number,
        fallback_text=text,
    )


def _create_document_result() -> DocumentGenerationResult:
    return DocumentGenerationResult(
        required_sections=["executive_summary", "architecture"],
        generated_sections={
            "executive_summary": EvaluatedSection(
                text="Retrieval latency measured 42 milliseconds.",
                source_citations=[
                    SourceCitation(source_filename="source.pdf", page_number=2)
                ],
            ),
            "architecture": EvaluatedSection(
                text="The system uses a retrieval pipeline.",
                source_citations=[
                    SourceCitation(source_filename="source.pdf", page_number=2),
                    SourceCitation(source_filename="missing.pdf", page_number=9),
                ],
            ),
        },
        final_export_path=Path("data/exports/proposal.docx"),
    )


def _create_benchmark(
    tmp_path: Path,
    judgments: list[FaithfulnessJudgment],
) -> tuple[DocumentEvaluationBenchmark, FakeOpenAI]:
    settings = Settings(exports_dir=tmp_path / "exports")
    openai_client = FakeOpenAI(judgments)
    benchmark = DocumentEvaluationBenchmark(
        settings=settings,
        openai_client=openai_client,  # type: ignore[arg-type]
    )
    return benchmark, openai_client


def test_evaluate_computes_metrics_and_exports_json_report(
    tmp_path: Path,
) -> None:
    benchmark, openai_client = _create_benchmark(
        tmp_path,
        [
            FaithfulnessJudgment(score=0.9, rationale="Supported by the cited page."),
            FaithfulnessJudgment(
                score=0.6,
                rationale="Partially supported by the valid cited page.",
            ),
        ],
    )

    report = benchmark.evaluate(
        document_result=_create_document_result(),
        expected_facts={
            "executive_summary": [
                "Retrieval latency measured 42 milliseconds",
                "Missing fact",
            ],
            "architecture": ["retrieval pipeline"],
        },
        retrieved_corpus_pages=[_create_page()],
    )

    assert report.template_completeness_rate == 1.0
    assert report.citation_grounding_rate == 0.75
    assert report.fact_recall_score == pytest.approx(0.75)
    assert report.faithfulness_score == pytest.approx(0.75)
    assert report.evaluated_section_count == 2
    assert report.field_results[0].fact_recall_score == 0.5
    assert report.field_results[1].citation_grounding_rate == 0.5
    assert len(report.field_results[1].warnings) == 1
    assert openai_client.completions.call_count == 2
    assert all(
        response_format is FaithfulnessJudgment
        for response_format in openai_client.completions.response_formats
    )
    assert (
        "42 milliseconds"
        in openai_client.completions.calls[0]["messages"][1]["content"]
    )

    report_path = tmp_path / "exports" / "benchmark_report.json"
    assert report_path.is_file()
    exported_report = BenchmarkReport.model_validate_json(
        report_path.read_text(encoding="utf-8")
    )
    assert exported_report == report


def test_evaluate_reports_missing_or_empty_required_sections(
    tmp_path: Path,
) -> None:
    benchmark, openai_client = _create_benchmark(tmp_path, [])
    document_result = DocumentGenerationResult(
        required_sections=["missing", "empty"],
        generated_sections={"empty": EvaluatedSection(text="  ")},
    )

    report = benchmark.evaluate(
        document_result=document_result,
        expected_facts={"missing": ["required fact"], "empty": []},
        retrieved_corpus_pages=[],
    )

    assert report.template_completeness_rate == 0.0
    assert report.fact_recall_score == 0.5
    assert report.faithfulness_score == 0.0
    assert all(not result.drafted for result in report.field_results)
    assert openai_client.completions.call_count == 0


def test_valid_citation_without_matching_indexed_page_has_zero_faithfulness(
    tmp_path: Path,
) -> None:
    benchmark, _ = _create_benchmark(
        tmp_path,
        [
            FaithfulnessJudgment(
                score=1.0,
                rationale="The judge output must not override absent evidence.",
            )
        ],
    )
    document_result = DocumentGenerationResult(
        required_sections=["summary"],
        generated_sections={
            "summary": EvaluatedSection(
                text="Unsupported statement.",
                source_citations=[
                    SourceCitation(source_filename="not-indexed.pdf", page_number=3)
                ],
            )
        },
    )

    report = benchmark.evaluate(document_result, {}, [_create_page()])

    assert report.citation_grounding_rate == 0.0
    assert report.faithfulness_score == 0.0
    assert report.field_results[0].faithfulness_rationale == (
        "No valid cited corpus pages support this section."
    )


@pytest.mark.parametrize(
    "score",
    [-0.01, 1.01, float("nan")],
)
def test_faithfulness_judgment_rejects_scores_outside_unit_interval(
    score: float,
) -> None:
    with pytest.raises(ValidationError):
        FaithfulnessJudgment(score=score, rationale="Invalid score.")


def test_fact_recall_is_case_insensitive_and_deterministic(
    tmp_path: Path,
) -> None:
    benchmark, _ = _create_benchmark(tmp_path, [])

    score = benchmark._fact_recall_score(
        "The System uses Qdrant for document retrieval.",
        ["qdrant for document retrieval", "GPU acceleration"],
    )

    assert score == 0.5
