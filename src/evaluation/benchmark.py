import json
import re
from pathlib import Path

from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from src.config import Settings, get_settings
from src.ingestion.models import DocumentPageMetadata

_WORD_PATTERN = re.compile(r"\b[\w'-]+\b", re.UNICODE)


class SourceCitation(BaseModel):
    """Source filename and page reference attached to generated content."""

    model_config = ConfigDict(extra="forbid", strict=True)

    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)


class EvaluatedSection(BaseModel):
    """Generated section text and explicit source citations."""

    model_config = ConfigDict(extra="forbid", strict=True)

    text: str
    source_citations: list[SourceCitation] = Field(default_factory=list)


class DocumentGenerationResult(BaseModel):
    """Generated sections and template requirements evaluated by the benchmark."""

    model_config = ConfigDict(extra="forbid", strict=True)

    required_sections: list[str] = Field(min_length=1)
    generated_sections: dict[str, EvaluatedSection]
    final_export_path: Path | None = None


class FaithfulnessJudgment(BaseModel):
    """Structured LLM assessment of support in cited corpus pages."""

    model_config = ConfigDict(extra="forbid", strict=True)

    score: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    rationale: str = Field(min_length=1)


class FieldEvaluationResult(BaseModel):
    """Evaluation metrics and diagnostics for one required document section."""

    model_config = ConfigDict(extra="forbid", strict=True)

    section_name: str = Field(min_length=1)
    drafted: bool
    citation_grounding_rate: float = Field(ge=0.0, le=1.0)
    fact_recall_score: float = Field(ge=0.0, le=1.0)
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    faithfulness_rationale: str
    warnings: list[str] = Field(default_factory=list)


class BenchmarkReport(BaseModel):
    """Aggregate and per-section evaluation metrics for a generated document."""

    model_config = ConfigDict(extra="forbid", strict=True)

    template_completeness_rate: float = Field(ge=0.0, le=1.0)
    citation_grounding_rate: float = Field(ge=0.0, le=1.0)
    fact_recall_score: float = Field(ge=0.0, le=1.0)
    faithfulness_score: float = Field(ge=0.0, le=1.0)
    field_results: list[FieldEvaluationResult]
    evaluated_section_count: int = Field(ge=0)


class DocumentEvaluationBenchmark:
    """Evaluate generated sections against indexed pages and expected facts."""

    def __init__(
        self,
        settings: Settings | None = None,
        openai_client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.openai_client = (
            openai_client
            if openai_client is not None
            else OpenAI(
                base_url=self.settings.openai_base_url,
                api_key=self.settings.openai_api_key,
            )
        )

    def evaluate(
        self,
        document_result: DocumentGenerationResult,
        expected_facts: dict[str, list[str]],
        retrieved_corpus_pages: list[DocumentPageMetadata],
    ) -> BenchmarkReport:
        """Evaluate, persist, and return a document benchmark report."""
        page_lookup = {
            (page.source_filename, page.page_number): page
            for page in retrieved_corpus_pages
        }
        field_results: list[FieldEvaluationResult] = []
        for section_name in document_result.required_sections:
            section = document_result.generated_sections.get(section_name)
            warnings: list[str] = []
            if section is None or not section.text.strip():
                warnings.append("Required section is missing or contains empty text.")
                field_results.append(
                    FieldEvaluationResult(
                        section_name=section_name,
                        drafted=False,
                        citation_grounding_rate=0.0,
                        fact_recall_score=self._fact_recall_score(
                            "",
                            expected_facts.get(section_name, []),
                        ),
                        faithfulness_score=0.0,
                        faithfulness_rationale=(
                            "No non-empty section text was available to evaluate."
                        ),
                        warnings=warnings,
                    )
                )
                continue

            valid_citations: list[SourceCitation] = []
            valid_citation_count = 0
            for citation in section.source_citations:
                page_key = (citation.source_filename, citation.page_number)
                if page_key not in page_lookup:
                    warnings.append(
                        "Citation does not match an indexed page: "
                        f"[{citation.source_filename}, p.{citation.page_number}]."
                    )
                else:
                    valid_citation_count += 1
                    if citation not in valid_citations:
                        valid_citations.append(citation)

            citation_rate = (
                valid_citation_count / len(section.source_citations)
                if section.source_citations
                else 0.0
            )
            fact_recall = self._fact_recall_score(
                section.text,
                expected_facts.get(section_name, []),
            )
            cited_pages = [
                page_lookup[(citation.source_filename, citation.page_number)]
                for citation in valid_citations
            ]
            judgment = self._judge_faithfulness(
                section_name=section_name,
                section_text=section.text,
                cited_pages=cited_pages,
            )
            field_results.append(
                FieldEvaluationResult(
                    section_name=section_name,
                    drafted=True,
                    citation_grounding_rate=citation_rate,
                    fact_recall_score=fact_recall,
                    faithfulness_score=judgment.score,
                    faithfulness_rationale=judgment.rationale,
                    warnings=warnings,
                )
            )

        section_count = len(document_result.required_sections)
        report = BenchmarkReport(
            template_completeness_rate=(
                sum(result.drafted for result in field_results) / section_count
            ),
            citation_grounding_rate=self._average(
                [result.citation_grounding_rate for result in field_results]
            ),
            fact_recall_score=self._average(
                [result.fact_recall_score for result in field_results]
            ),
            faithfulness_score=self._average(
                [result.faithfulness_score for result in field_results]
            ),
            field_results=field_results,
            evaluated_section_count=section_count,
        )
        self._export_report(report)
        return report

    def _fact_recall_score(self, section_text: str, expected_facts: list[str]) -> float:
        if not expected_facts:
            return 1.0

        normalized_section = self._normalize_text(section_text)
        matched_facts = sum(
            bool(self._normalize_text(fact))
            and self._normalize_text(fact) in normalized_section
            for fact in expected_facts
        )
        return matched_facts / len(expected_facts)

    def _judge_faithfulness(
        self,
        section_name: str,
        section_text: str,
        cited_pages: list[DocumentPageMetadata],
    ) -> FaithfulnessJudgment:
        evidence = [
            {
                "source_filename": page.source_filename,
                "page_number": page.page_number,
                "text": page.fallback_text or "",
                "image_path": str(page.image_path),
            }
            for page in cited_pages
        ]
        response = self.openai_client.beta.chat.completions.parse(
            model=self.settings.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Evaluate whether the section is factually supported by "
                        "the supplied cited pages. Penalize unsupported claims, "
                        "contradictions, and hallucinations. If no cited evidence "
                        "is supplied, assign a score of 0. Return a score from 0 "
                        "to 1 and a concise rationale."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Section: {section_name}\n"
                        f"Draft:\n{section_text}\n"
                        f"Cited pages:\n"
                        f"{json.dumps(evidence, ensure_ascii=False, indent=2)}"
                    ),
                },
            ],
            response_format=FaithfulnessJudgment,
        )
        judgment = response.choices[0].message.parsed
        if judgment is None:
            raise ValueError(
                f"The LLM returned no structured faithfulness judgment for "
                f"section {section_name!r}."
            )
        if not cited_pages:
            return FaithfulnessJudgment(
                score=0.0,
                rationale="No valid cited corpus pages support this section.",
            )
        return judgment

    def _export_report(self, report: BenchmarkReport) -> Path:
        self.settings.exports_dir.mkdir(parents=True, exist_ok=True)
        report_path = self.settings.exports_dir / "benchmark_report.json"
        report_path.write_text(
            json.dumps(report.model_dump(mode="json"), ensure_ascii=False, indent=2)
            + "\n",
            encoding="utf-8",
        )
        return report_path

    def _average(self, scores: list[float]) -> float:
        return sum(scores) / len(scores) if scores else 1.0

    def _normalize_text(self, text: str) -> str:
        return " ".join(_WORD_PATTERN.findall(text.casefold()))
