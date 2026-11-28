from typing import Literal

import pytest
from openai import OpenAI
from pydantic import BaseModel

from src.config import get_settings


class InferenceResponse(BaseModel):
    status: Literal["ok"]
    message: str


@pytest.mark.integration
def test_local_llm_returns_structured_output() -> None:
    settings = get_settings()

    with OpenAI(
        base_url=settings.openai_base_url,
        api_key=settings.openai_api_key,
    ) as client:
        completion = client.beta.chat.completions.parse(
            model=settings.llm_model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Return the requested information using the provided "
                        "structured response format."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        'Return status "ok" and a brief message confirming '
                        "structured output works."
                    ),
                },
            ],
            response_format=InferenceResponse,
        )

    parsed_response = completion.choices[0].message.parsed
    assert parsed_response is not None
    assert parsed_response.status == "ok"
    assert parsed_response.message.strip()
