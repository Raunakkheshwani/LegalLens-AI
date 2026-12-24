"""Minimal LangChain-compatible Gemini chat wrapper using installed ``google-genai``.

Avoids adding a new dependency (``langchain-google-genai``) while exposing the
standard ``.invoke(prompt) -> AIMessage`` interface expected by ``graph.py``
and ``evaluate.py`` (RAGAS ``LangchainLLMWrapper``).
"""
from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult


class GeminiChatModel(BaseChatModel):
    """Thin ``BaseChatModel`` wrapper around ``google.genai.Client``."""

    model: str = "gemini-2.5-flash"
    api_key: str
    temperature: float = 0.7

    @property
    def _llm_type(self) -> str:
        return "gemini-genai"

    def _messages_to_contents(self, messages: list[BaseMessage]) -> str:
        parts = []
        for msg in messages:
            content = msg.content if isinstance(msg.content, str) else str(msg.content)
            parts.append(content)
        return "\n\n".join(parts)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        client = genai.Client(api_key=self.api_key)
        cfg = types.GenerateContentConfig(
            temperature=self.temperature,
            stop_sequences=stop,
        )
        prompt = self._messages_to_contents(messages)
        response = client.models.generate_content(
            model=self.model,
            contents=prompt,
            config=cfg,
        )
        text = response.text or ""
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])
