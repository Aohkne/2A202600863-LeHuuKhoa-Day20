"""LLM client abstraction.

Production note: agents should depend on this interface instead of importing an SDK directly.
"""

from dataclasses import dataclass

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from multi_agent_research_lab.core.config import get_settings
from multi_agent_research_lab.core.errors import StudentTodoError


@dataclass(frozen=True)
class LLMResponse:
    content: str
    input_tokens: int | None = None
    output_tokens: int | None = None
    cost_usd: float | None = None


class LLMClient:
    """OpenAI-compatible LLM client (works with OpenAI, NVIDIA NIM, or any compatible endpoint)."""

    def __init__(self) -> None:
        settings = get_settings()
        api_key = settings.llm_api_key or settings.openai_api_key
        self._model = settings.llm_model or settings.openai_model
        if not api_key:
            raise StudentTodoError("TODO(student): set LLM_API_KEY (or OPENAI_API_KEY) in .env")
        self._client = OpenAI(api_key=api_key, base_url=settings.llm_base_url or None)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def complete(self, system_prompt: str, user_prompt: str) -> LLMResponse:
        """Return a model completion."""

        response = self._client.chat.completions.create(
            model=self._model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )
        choice = response.choices[0].message.content or ""
        usage = response.usage
        return LLMResponse(
            content=choice,
            input_tokens=usage.prompt_tokens if usage else None,
            output_tokens=usage.completion_tokens if usage else None,
        )
