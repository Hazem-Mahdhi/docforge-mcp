from pathlib import Path
from typing import Any

import pytest
from docx import Document
from docx.enum.text import WD_COLOR_INDEX

from src.config import Settings
from src.mcp_server.docx_engine import (
    DocxTemplateEngine,
    MissingTemplateVariablesError,
    TemplateNotFoundError,
)


def _create_template(template_path: Path) -> None:
    template_path.parent.mkdir(parents=True, exist_ok=True)
    document = Document()
    document.add_paragraph("AI summary: {{ summary }}")
    document.add_paragraph("User note: {{ user_note }}")
    document.save(template_path)


def _create_engine(tmp_path: Path) -> DocxTemplateEngine:
    return DocxTemplateEngine(
        settings=Settings(
            templates_dir=tmp_path / "templates",
            exports_dir=tmp_path / "exports",
        )
    )


def test_list_templates_returns_undeclared_variables(tmp_path: Path) -> None:
    engine = _create_engine(tmp_path)
    _create_template(engine.settings.templates_dir / "brief.docx")

    assert engine.list_templates() == {
        "brief.docx": {"summary", "user_note"},
    }


def test_render_template_highlights_only_ai_generated_fields(
    tmp_path: Path,
) -> None:
    engine = _create_engine(tmp_path)
    _create_template(engine.settings.templates_dir / "brief.docx")

    output_path = engine.render_template(
        template_name="brief.docx",
        context={
            "summary": "Generated summary",
            "user_note": "User-provided note",
            "__ai_generated_fields__": ["summary"],
        },
        output_filename="rendered-brief",
    )

    assert output_path == tmp_path / "exports" / "rendered-brief.docx"
    rendered = Document(output_path)
    assert [paragraph.text for paragraph in rendered.paragraphs] == [
        "AI summary: Generated summary",
        "User note: User-provided note",
    ]
    assert rendered.paragraphs[0].runs[-1].font.highlight_color == WD_COLOR_INDEX.YELLOW
    assert rendered.paragraphs[1].runs[-1].font.highlight_color is None


def test_render_template_can_disable_ai_highlighting(tmp_path: Path) -> None:
    engine = _create_engine(tmp_path)
    _create_template(engine.settings.templates_dir / "brief.docx")

    output_path = engine.render_template(
        template_name="brief.docx",
        context={
            "summary": "Generated summary",
            "user_note": "User-provided note",
            "__ai_generated_fields__": ["summary"],
        },
        output_filename="plain.docx",
        highlight_ai_fields=False,
    )

    rendered = Document(output_path)
    assert all(
        run.font.highlight_color is None
        for paragraph in rendered.paragraphs
        for run in paragraph.runs
    )


def test_render_template_reports_missing_variables(tmp_path: Path) -> None:
    engine = _create_engine(tmp_path)
    _create_template(engine.settings.templates_dir / "brief.docx")

    with pytest.raises(MissingTemplateVariablesError) as error:
        engine.render_template(
            template_name="brief.docx",
            context={"summary": "Generated summary"},
            output_filename="incomplete",
        )

    assert error.value.missing_variables == frozenset({"user_note"})


def test_missing_template_raises_domain_exception(tmp_path: Path) -> None:
    engine = _create_engine(tmp_path)

    with pytest.raises(TemplateNotFoundError):
        engine.get_required_variables("missing.docx")


@pytest.mark.parametrize(
    "context",
    [
        {"summary": "Generated summary", "__ai_generated_fields__": "summary"},
        {"summary": "Generated summary", "__ai_generated_fields__": ["missing"]},
        {"summary": 42, "__ai_generated_fields__": ["summary"]},
    ],
)
def test_render_template_validates_ai_field_metadata(
    tmp_path: Path,
    context: dict[str, Any],
) -> None:
    engine = _create_engine(tmp_path)
    _create_template(engine.settings.templates_dir / "brief.docx")

    with pytest.raises(ValueError):
        engine.render_template(
            template_name="brief.docx",
            context=context,
            output_filename="invalid",
        )


@pytest.mark.parametrize(
    ("template_name", "output_filename"),
    [
        ("../brief.docx", "valid"),
        ("brief.docx", "../outside.docx"),
        ("brief.docx", "invalid.pdf"),
    ],
)
def test_render_template_rejects_invalid_filenames(
    tmp_path: Path,
    template_name: str,
    output_filename: str,
) -> None:
    engine = _create_engine(tmp_path)
    _create_template(engine.settings.templates_dir / "brief.docx")

    with pytest.raises(ValueError):
        engine.render_template(
            template_name=template_name,
            context={"summary": "Generated summary", "user_note": "Note"},
            output_filename=output_filename,
        )
