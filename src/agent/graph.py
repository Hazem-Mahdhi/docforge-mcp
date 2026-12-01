import json
import re
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from openai import OpenAI
from pydantic import BaseModel, ConfigDict, Field

from src.agent.state import (
    DocumentWorkflowState,
    GeneratedSection,
    PageCitation,
)
from src.config import Settings, get_settings
from src.ingestion.retriever import MultimodalRetriever
from src.mcp_server.docx_engine import DocxTemplateEngine

_CITATION_PATTERN = re.compile(r"\[([^\[\]]+),\s*p\.(\d+)\]")


class CitationReference(BaseModel):
    """A model-provided citation reference that must match retrieved evidence."""

    model_config = ConfigDict(extra="forbid", strict=True)

    source_filename: str = Field(min_length=1)
    page_number: int = Field(ge=1)


class StructuredSectionDraft(BaseModel):
    """Structured model output for one generated template section."""

    model_config = ConfigDict(extra="forbid", strict=True)

    text: str
    citations: list[CitationReference] = Field(default_factory=list)


class DocumentAuditError(RuntimeError):
    """Raised when a draft fails citation or completeness audits after retries."""

    def __init__(self, feedback: list[str], retry_count: int) -> None:
        self.feedback = tuple(feedback)
        self.retry_count = retry_count
        super().__init__(
            "Document draft failed its audit after "
            f"{retry_count} retries: {'; '.join(feedback)}"
        )


class DocumentOrchestrator:
    """Run a domain-agnostic, evidence-grounded document generation workflow."""

    def __init__(
        self,
        settings: Settings | None = None,
        retriever: MultimodalRetriever | None = None,
        template_engine: DocxTemplateEngine | None = None,
        openai_client: OpenAI | None = None,
        top_k: int = 3,
        max_retries: int = 2,
    ) -> None:
        if top_k < 1:
            raise ValueError("top_k must be greater than zero.")
        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        self.settings = settings or get_settings()
        self.retriever = (
            retriever
            if retriever is not None
            else MultimodalRetriever(settings=self.settings)
        )
        self.template_engine = (
            template_engine
            if template_engine is not None
            else DocxTemplateEngine(settings=self.settings)
        )
        self.openai_client = (
            openai_client
            if openai_client is not None
            else OpenAI(
                base_url=self.settings.openai_base_url,
                api_key=self.settings.openai_api_key,
            )
        )
        self.top_k = top_k
        self.max_retries = max_retries
        self.graph = self._build_graph()

    def invoke(self, state: DocumentWorkflowState) -> DocumentWorkflowState:
        """Execute the compiled document workflow graph."""
        return self.graph.invoke(state)

    def _build_graph(self) -> Any:
        builder = StateGraph(DocumentWorkflowState)
        builder.add_node("plan_sections", self.plan_sections)
        builder.add_node("retrieve_evidence", self.retrieve_evidence)
        builder.add_node("draft_sections", self.draft_sections)
        builder.add_node("audit_and_render", self.audit_and_render)

        builder.add_edge(START, "plan_sections")
        builder.add_edge("plan_sections", "retrieve_evidence")
        builder.add_edge("retrieve_evidence", "draft_sections")
        builder.add_edge("draft_sections", "audit_and_render")
        builder.add_conditional_edges(
            "audit_and_render",
            self._route_after_audit,
            {
                "draft_sections": "draft_sections",
                "done": END,
            },
        )
        return builder.compile()

    def plan_sections(
        self,
        state: DocumentWorkflowState,
    ) -> dict[str, list[str]]:
        """Determine which required template fields need generated content."""
        required_variables = self.template_engine.get_required_variables(
            state["template_name"]
        )
        human_provided_fields = set(state["user_inputs"])
        missing_fields = sorted(required_variables - human_provided_fields)
        return {"target_sections": missing_fields}

    def retrieve_evidence(
        self,
        state: DocumentWorkflowState,
    ) -> dict[str, dict[str, list[PageCitation]]]:
        """Retrieve and label evidence independently for every generated field."""
        evidence_by_section: dict[str, list[PageCitation]] = {}
        user_inputs = json.dumps(state["user_inputs"], ensure_ascii=False)
        for section_name in state["target_sections"]:
            query = (
                f"Evidence for the document section '{section_name}'. "
                f"Human-provided context: {user_inputs}"
            )
            retrieval_results = self.retriever.search(
                query=query,
                top_k=self.top_k,
            )
            evidence_by_section[section_name] = [
                PageCitation(
                    source_filename=result.metadata.source_filename,
                    page_number=result.metadata.page_number,
                    image_path=result.metadata.image_path,
                    score=result.similarity_score,
                    excerpt=result.metadata.fallback_text,
                )
                for result in retrieval_results
            ]

        return {"retrieved_evidence": evidence_by_section}

    def draft_sections(
        self,
        state: DocumentWorkflowState,
    ) -> dict[str, dict[str, GeneratedSection] | list[str]]:
        """Generate each missing template field using only user input and evidence."""
        generated_sections: dict[str, GeneratedSection] = {}
        feedback: list[str] = []

        for section_name in state["target_sections"]:
            evidence = state["retrieved_evidence"].get(section_name, [])
            response = self.openai_client.beta.chat.completions.parse(
                model=self.settings.llm_model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "Draft one document section grounded strictly in the "
                            "provided human input and retrieved evidence. Do not "
                            "introduce unsupported facts. Cite sources using the "
                            "provided source filename and page number. Return only "
                            "citations that exactly match retrieved evidence."
                        ),
                    },
                    {
                        "role": "user",
                        "content": self._build_drafting_prompt(
                            section_name=section_name,
                            user_inputs=state["user_inputs"],
                            evidence=evidence,
                            audit_feedback=state["audit_feedback"],
                        ),
                    },
                ],
                response_format=StructuredSectionDraft,
            )
            message = response.choices[0].message
            parsed_draft = message.parsed
            if parsed_draft is None:
                raise ValueError(
                    f"The LLM returned no structured draft for section "
                    f"{section_name!r}."
                )

            valid_evidence = {
                (citation.source_filename, citation.page_number): citation
                for citation in evidence
            }
            valid_citations: list[PageCitation] = []
            for citation in parsed_draft.citations:
                key = (citation.source_filename, citation.page_number)
                matched_citation = valid_evidence.get(key)
                if matched_citation is None:
                    feedback.append(
                        f"Section {section_name!r} cited an un-retrieved source "
                        f"[{citation.source_filename}, p.{citation.page_number}]."
                    )
                elif matched_citation not in valid_citations:
                    valid_citations.append(matched_citation)

            citation_suffix = " ".join(
                self._format_citation(citation) for citation in valid_citations
            )
            draft_text = parsed_draft.text.strip()
            if not draft_text:
                feedback.append(f"Section {section_name!r} contains empty text.")
                continue
            if citation_suffix and not all(
                self._format_citation(citation) in draft_text
                for citation in valid_citations
            ):
                draft_text = f"{draft_text} {citation_suffix}".strip()
            generated_sections[section_name] = GeneratedSection(
                text=draft_text,
                source_citations=valid_citations,
            )

        return {
            "generated_sections": generated_sections,
            "audit_feedback": feedback,
        }

    def audit_and_render(
        self,
        state: DocumentWorkflowState,
    ) -> dict[str, str | list[str] | int | None]:
        """Validate citations, retry failed drafts, then render the reviewed draft."""
        feedback = list(state["audit_feedback"])
        for section_name in state["target_sections"]:
            generated_section = state["generated_sections"].get(section_name)
            if generated_section is None or not generated_section.text.strip():
                feedback.append(
                    f"Section {section_name!r} is missing or contains empty text."
                )
                continue
            if not generated_section.source_citations:
                feedback.append(
                    f"Section {section_name!r} contains no valid source citations."
                )
                continue

            evidence_keys = {
                (citation.source_filename, citation.page_number)
                for citation in state["retrieved_evidence"].get(section_name, [])
            }
            inline_citations = {
                (source_filename, int(page_number))
                for source_filename, page_number in _CITATION_PATTERN.findall(
                    generated_section.text
                )
            }
            for citation_key in inline_citations:
                if citation_key not in evidence_keys:
                    feedback.append(
                        f"Section {section_name!r} contains inline citation "
                        f"[{citation_key[0]}, p.{citation_key[1]}] that is not "
                        "in retrieved evidence."
                    )

            for citation in generated_section.source_citations:
                citation_key = (citation.source_filename, citation.page_number)
                citation_text = self._format_citation(citation)
                if citation_key not in evidence_keys:
                    feedback.append(
                        f"Section {section_name!r} contains citation "
                        f"{citation_text} that is not in retrieved evidence."
                    )
                if citation_text not in generated_section.text:
                    feedback.append(
                        f"Section {section_name!r} is missing inline citation "
                        f"{citation_text}."
                    )

        if feedback:
            if state["retry_count"] >= self.max_retries:
                raise DocumentAuditError(feedback, state["retry_count"])
            return {
                "audit_feedback": feedback,
                "retry_count": state["retry_count"] + 1,
                "final_export_path": None,
            }

        render_context: dict[str, Any] = dict(state["user_inputs"])
        for section_name, generated_section in state["generated_sections"].items():
            render_context[section_name] = generated_section.text
        render_context["__ai_generated_fields__"] = state["target_sections"]
        output_path = self.template_engine.render(
            template_name=state["template_name"],
            context=render_context,
            output_filename=state["output_filename"],
            highlight_ai_fields=True,
        )
        return {
            "audit_feedback": [],
            "final_export_path": str(output_path),
        }

    def _route_after_audit(
        self,
        state: DocumentWorkflowState,
    ) -> Literal["draft_sections", "done"]:
        return "draft_sections" if state["audit_feedback"] else "done"

    def _build_drafting_prompt(
        self,
        section_name: str,
        user_inputs: dict[str, Any],
        evidence: list[PageCitation],
        audit_feedback: list[str],
    ) -> str:
        serialized_evidence = [
            {
                "citation": self._format_citation(citation),
                "source_filename": citation.source_filename,
                "page_number": citation.page_number,
                "fallback_text": citation.excerpt,
                "image_path": str(citation.image_path),
            }
            for citation in evidence
        ]
        return (
            f"Section key: {section_name}\n"
            f"Human-provided inputs:\n"
            f"{json.dumps(user_inputs, ensure_ascii=False, indent=2)}\n"
            f"Retrieved evidence:\n"
            f"{json.dumps(serialized_evidence, ensure_ascii=False, indent=2)}\n"
            f"Audit feedback from the previous attempt:\n"
            f"{json.dumps(audit_feedback, ensure_ascii=False, indent=2)}\n"
            "Return concise, accurate section text and citations referencing only "
            "the retrieved evidence above."
        )

    def _format_citation(self, citation: PageCitation) -> str:
        return f"[{citation.source_filename}, p.{citation.page_number}]"
