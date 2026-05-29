"""LLM providers. Default = Groq (OpenAI-compatible). Both support streaming."""
from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Iterator

from backend.core.config import get_settings
from backend.core.logger import get_logger

log = get_logger(__name__)

Message = dict[str, str]  # {"role": "...", "content": "..."}


class BaseLLM(ABC):
    @abstractmethod
    def chat(self, messages: list[Message], temperature: float = 0.2) -> str: ...

    @abstractmethod
    def stream(
        self, messages: list[Message], temperature: float = 0.2
    ) -> Iterator[str]: ...


class GroqLLM(BaseLLM):
    def __init__(self, api_key: str, model: str) -> None:
        from groq import Groq

        if not api_key:
            raise ValueError("GROQ_API_KEY is missing.")
        self._client = Groq(api_key=api_key)
        self._model = model
        log.info("Groq LLM initialized (model=%s)", model)

    def chat(self, messages: list[Message], temperature: float = 0.2) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
        )
        return resp.choices[0].message.content or ""

    def stream(
        self, messages: list[Message], temperature: float = 0.2
    ) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta


class OpenAILLM(BaseLLM):
    def __init__(self, api_key: str, model: str) -> None:
        from openai import OpenAI

        if not api_key:
            raise ValueError("OPENAI_API_KEY is missing.")
        self._client = OpenAI(api_key=api_key)
        self._model = model
        log.info("OpenAI LLM initialized (model=%s)", model)

    def chat(self, messages: list[Message], temperature: float = 0.2) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
        )
        return resp.choices[0].message.content or ""

    def stream(
        self, messages: list[Message], temperature: float = 0.2
    ) -> Iterator[str]:
        stream = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content if chunk.choices else None
            if delta:
                yield delta


def get_llm() -> BaseLLM:
    """Factory. Picks backend from settings."""
    s = get_settings()
    if s.llm_provider == "openai":
        return OpenAILLM(s.openai_api_key, s.openai_model)
    return GroqLLM(s.groq_api_key, s.groq_model)
