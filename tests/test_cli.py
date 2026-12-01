from __future__ import annotations

from pathlib import Path
from typing import Any

from typer.testing import CliRunner

import src.cli as cli_module
from src.agent.state import GeneratedSection, PageCitation
from src.config import Settings

runner = CliRunner()


def test_cli_lists_all_commands() -> None:
    result = runner.invoke(cli_module.app, ["--help"])

    assert result.exit_code == 0
    assert "ingest" in result.output
    assert "search" in result.output
    assert "generate" in result.output
    assert "setup-demo" in result.output


def test_setup_demo_creates_configured_template(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    settings = Settings(templates_dir=tmp_path / "templates")
    monkeypatch.setattr(cli_module, "get_settings", lambda: settings)

    result = runner.invoke(cli_module.app, ["setup-demo"])

    assert result.exit_code == 0
    assert (settings.templates_dir / "technical_proposal.docx").is_file()
    assert "Created demo template" in result.output


def test_search_prints_ranked_maxsim_table(
    monkeypatch: Any,
) -> None:
    class FakeRetriever:
        def __init__(self, settings: Settings) -> None:
            self.client = self
            self.closed = False

        def search(self, query: str, top_k: int) -> list[Any]:
            return [
                type(
                    "SearchResult",
                    (),
                    {
                        "similarity_score": 0.91234,
                        "metadata": type(
                            "Metadata",
                            (),
                            {
                                "source_filename": "report.pdf",
                                "page_number": 4,
                                "fallback_text": "The benchmark result.",
                            },
                        )(),
                    },
                )()
            ]

        def close(self) -> None:
            self.closed = True

    retriever = FakeRetriever(Settings())
    monkeypatch.setattr(
        cli_module,
        "MultimodalRetriever",
        lambda settings: retriever,
    )

    result = runner.invoke(cli_module.app, ["search", "benchmark", "--top-k", "1"])

    assert result.exit_code == 0
    assert "report.pdf" in result.output
    assert "0.9123" in result.output
    assert "The benchmark result." in result.output
    assert retriever.closed


def test_generate_parses_inputs_and_prints_section_summary(
    monkeypatch: Any,
) -> None:
    citation = PageCitation(
        source_filename="report.pdf",
        page_number=4,
        image_path=Path("data/processed_pages/report/page_0004.png"),
        score=0.88,
    )

    class FakeClient:
        def __init__(self) -> None:
            self.closed = False

        def close(self) -> None:
            self.closed = True

    class FakeOrchestrator:
        def __init__(self, settings: Settings) -> None:
            self.retriever = type(
                "Retriever",
                (),
                {"client": FakeClient()},
            )()
            self.openai_client = FakeClient()
            self.received_state: dict[str, Any] | None = None

        def invoke(self, state: dict[str, Any]) -> dict[str, Any]:
            self.received_state = state
            return {
                **state,
                "target_sections": ["executive_summary"],
                "generated_sections": {
                    "executive_summary": GeneratedSection(
                        text="A grounded summary.",
                        source_citations=[citation],
                    )
                },
                "final_export_path": "data/exports/proposal.docx",
            }

    orchestrator = FakeOrchestrator(Settings())
    monkeypatch.setattr(
        cli_module,
        "DocumentOrchestrator",
        lambda settings: orchestrator,
    )

    result = runner.invoke(
        cli_module.app,
        [
            "generate",
            "--template",
            "technical_proposal.docx",
            "--output",
            "proposal",
            "--input",
            "client_name=Acme Corp",
            "--input",
            "project_title=Atlas",
        ],
    )

    assert result.exit_code == 0
    assert orchestrator.received_state is not None
    assert orchestrator.received_state["user_inputs"] == {
        "client_name": "Acme Corp",
        "project_title": "Atlas",
    }
    assert "executive_summary" in result.output
    assert "report.pdf, p.4" in result.output
    assert "0.880" in result.output
    assert "data/exports/proposal.docx" in result.output


def test_generate_rejects_duplicate_input_keys() -> None:
    result = runner.invoke(
        cli_module.app,
        [
            "generate",
            "--template",
            "proposal.docx",
            "--output",
            "proposal",
            "--input",
            "client=Acme",
            "--input",
            "client=Other",
        ],
    )

    assert result.exit_code != 0
    assert "Duplicate --input key" in result.output
