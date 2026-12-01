from collections.abc import Iterator
from pathlib import Path
from typing import Any

from docx import Document
from docx.document import Document as DocumentObject
from docx.enum.text import WD_COLOR_INDEX
from docx.table import Table
from docx.text.paragraph import Paragraph
from docxtpl import DocxTemplate
from pydantic import TypeAdapter, ValidationError

from src.config import Settings, get_settings

_CONTEXT_ADAPTER = TypeAdapter(dict[str, Any])
_AI_FIELDS_KEY = "__ai_generated_fields__"


class TemplateNotFoundError(FileNotFoundError):
    """Raised when a requested Word template does not exist."""


class MissingTemplateVariablesError(ValueError):
    """Raised when the render context omits variables required by a template."""

    def __init__(self, template_name: str, missing_variables: set[str]) -> None:
        self.template_name = template_name
        self.missing_variables = frozenset(missing_variables)
        variable_list = ", ".join(sorted(missing_variables))
        super().__init__(
            f"Template {template_name!r} is missing required variables: "
            f"{variable_list}."
        )


class DocxTemplateEngine:
    """Inspect and deterministically render Word templates from validated data."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def list_templates(self) -> dict[str, set[str]]:
        """Return each template filename and its undeclared Jinja variables."""
        self.settings.templates_dir.mkdir(parents=True, exist_ok=True)
        templates_dir = self.settings.templates_dir.resolve()
        return {
            template_path.relative_to(templates_dir).as_posix(): (
                self.get_required_variables(
                    template_path.relative_to(templates_dir).as_posix()
                )
            )
            for template_path in sorted(templates_dir.rglob("*.docx"))
            if template_path.is_file()
        }

    def get_required_variables(self, template_name: str) -> set[str]:
        """Return undeclared Jinja variables used by a Word template."""
        template_path = self._template_path(template_name)
        template = DocxTemplate(template_path)
        return template.get_undeclared_template_variables()

    def render_template(
        self,
        template_name: str,
        context: dict[str, Any],
        output_filename: str,
        highlight_ai_fields: bool = True,
    ) -> Path:
        """Render a template into the configured export directory."""
        try:
            validated_context = _CONTEXT_ADAPTER.validate_python(
                context,
                strict=True,
            )
        except ValidationError as error:
            raise ValueError(f"Invalid template context: {error}") from error

        ai_field_names = self._get_ai_field_names(validated_context)
        template_context = {
            key: value
            for key, value in validated_context.items()
            if key != _AI_FIELDS_KEY
        }
        template_path = self._template_path(template_name)
        template = DocxTemplate(template_path)
        required_variables = template.get_undeclared_template_variables()
        missing_variables = required_variables.difference(template_context)
        if missing_variables:
            raise MissingTemplateVariablesError(template_name, missing_variables)

        ai_values = [
            template_context[field_name]
            for field_name in ai_field_names
            if isinstance(template_context[field_name], str)
        ]
        template.render(template_context)

        self.settings.exports_dir.mkdir(parents=True, exist_ok=True)
        output_path = self._output_path(output_filename)
        template.save(output_path)
        if highlight_ai_fields and ai_values:
            self._highlight_ai_values(output_path, ai_values)
        return output_path

    def render(
        self,
        template_name: str,
        context: dict[str, Any],
        output_filename: str,
        highlight_ai_fields: bool = True,
    ) -> Path:
        """Render a template using the validated deterministic renderer."""
        return self.render_template(
            template_name=template_name,
            context=context,
            output_filename=output_filename,
            highlight_ai_fields=highlight_ai_fields,
        )

    def _template_path(self, template_name: str) -> Path:
        relative_path = Path(template_name)
        if (
            not template_name
            or "\\" in template_name
            or relative_path.is_absolute()
            or relative_path.suffix.lower() != ".docx"
        ):
            raise ValueError("template_name must be a relative .docx path.")

        templates_dir = self.settings.templates_dir.resolve()
        template_path = (templates_dir / relative_path).resolve()
        if not template_path.is_relative_to(templates_dir):
            raise ValueError("template_name must stay within the templates directory.")
        if not template_path.is_file():
            raise TemplateNotFoundError(
                f"Word template does not exist: {template_path}"
            )
        return template_path

    def _output_path(self, output_filename: str) -> Path:
        if (
            not output_filename
            or Path(output_filename).name != output_filename
            or "\\" in output_filename
            or output_filename in {".", ".."}
        ):
            raise ValueError("output_filename must be a filename, not a path.")
        if Path(output_filename).suffix.lower() not in {"", ".docx"}:
            raise ValueError("output_filename must use the .docx extension.")

        filename = (
            output_filename
            if output_filename.lower().endswith(".docx")
            else f"{output_filename}.docx"
        )
        return self.settings.exports_dir / filename

    def _get_ai_field_names(self, context: dict[str, Any]) -> set[str]:
        raw_field_names = context.get(_AI_FIELDS_KEY, [])
        if not isinstance(raw_field_names, list) or not all(
            isinstance(field_name, str) and field_name for field_name in raw_field_names
        ):
            raise ValueError(
                f"{_AI_FIELDS_KEY} must be a list of non-empty context key names."
            )

        invalid_field_names = {
            field_name
            for field_name in raw_field_names
            if field_name not in context or not isinstance(context[field_name], str)
        }
        if invalid_field_names:
            invalid_list = ", ".join(sorted(invalid_field_names))
            raise ValueError(
                f"AI-generated fields must name string-valued context entries: "
                f"{invalid_list}."
            )
        return set(raw_field_names)

    def _highlight_ai_values(
        self,
        output_path: Path,
        ai_values: list[str],
    ) -> None:
        document = Document(output_path)
        for paragraph in self._iter_document_paragraphs(document):
            self._highlight_matching_runs(paragraph, ai_values)
        document.save(output_path)

    def _iter_document_paragraphs(
        self,
        document: DocumentObject,
    ) -> Iterator[Paragraph]:
        yield from document.paragraphs
        for table in document.tables:
            yield from self._iter_table_paragraphs(table)
        for section in document.sections:
            yield from section.header.paragraphs
            for table in section.header.tables:
                yield from self._iter_table_paragraphs(table)
            yield from section.footer.paragraphs
            for table in section.footer.tables:
                yield from self._iter_table_paragraphs(table)

    def _iter_table_paragraphs(self, table: Table) -> Iterator[Paragraph]:
        for row in table.rows:
            for cell in row.cells:
                yield from cell.paragraphs
                for nested_table in cell.tables:
                    yield from self._iter_table_paragraphs(nested_table)

    def _highlight_matching_runs(
        self,
        paragraph: Paragraph,
        ai_values: list[str],
    ) -> None:
        run_spans: list[tuple[int, int, Any]] = []
        cursor = 0
        for run in paragraph.runs:
            run_end = cursor + len(run.text)
            run_spans.append((cursor, run_end, run))
            cursor = run_end

        paragraph_text = paragraph.text
        for ai_value in ai_values:
            if not ai_value:
                continue
            search_offset = 0
            while (match_start := paragraph_text.find(ai_value, search_offset)) != -1:
                match_end = match_start + len(ai_value)
                for run_start, run_end, run in run_spans:
                    if run_start < match_end and run_end > match_start:
                        run.font.highlight_color = WD_COLOR_INDEX.YELLOW
                search_offset = match_start + 1
