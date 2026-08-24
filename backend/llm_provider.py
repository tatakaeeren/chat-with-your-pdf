"""LLM provider abstraction supporting Groq and Google Gemini free tiers.

Provider is selected via the LLM_PROVIDER environment variable:
  - "groq"   → llama-3.1-8b-instant via Groq API (default)
  - "gemini" → gemini-1.5-flash via Google Generative AI API

API keys are loaded exclusively from .env — never hardcoded, never
exposed to the frontend.
"""

import logging
import os
import re
from abc import ABC, abstractmethod
from typing import List, Optional

from dotenv import load_dotenv

load_dotenv()
logger = logging.getLogger(__name__)


_THINK_TAG_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by some models (e.g. Qwen)."""
    return _THINK_TAG_RE.sub("", text).strip()


class BaseLLMProvider(ABC):
    """Abstract base class for LLM providers.

    All providers must implement the ``generate`` method, which takes a
    list of messages in the OpenAI-compatible chat format and returns a
    response string.
    """

    @abstractmethod
    def generate(
        self,
        messages: List[dict],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a response from the LLM.

        Args:
            messages: List of message dicts with "role" and "content" keys.
                      Roles: "system", "user", "assistant".
            temperature: Sampling temperature (0 = deterministic, 1 = creative).
            max_tokens: Maximum tokens in the response.

        Returns:
            The model's text response as a string.

        Raises:
            RuntimeError: If the API call fails.
        """


class GroqProvider(BaseLLMProvider):
    """LLM provider backed by Groq's free-tier API.

    Uses the ``llama-3.1-8b-instant`` model — fast, free, and capable.

    Args:
        api_key: Groq API key. Defaults to GROQ_API_KEY environment variable.
        model: Model identifier. Defaults to "llama-3.1-8b-instant".
    """

    DEFAULT_MODEL = "openai/gpt-oss-20b"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        """Initialize the Groq client."""
        from groq import Groq  # type: ignore

        resolved_key = api_key or os.getenv("GROQ_API_KEY")
        if not resolved_key:
            raise ValueError("GROQ_API_KEY is not set in environment or .env file.")

        self._client = Groq(api_key=resolved_key)
        # Allow overriding via GROQ_MODEL env var (useful when default model changes)
        self.model = model or os.getenv("GROQ_MODEL") or self.DEFAULT_MODEL
        logger.info("GroqProvider initialized with model: %s", self.model)

    def generate(
        self,
        messages: List[dict],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a response using the Groq API.

        Args:
            messages: Chat messages in OpenAI format.
            temperature: Sampling temperature.
            max_tokens: Max completion tokens.

        Returns:
            Model response text.

        Raises:
            RuntimeError: On API failure.
        """
        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return _strip_thinking_tags(response.choices[0].message.content or "")
        except Exception as exc:
            logger.error("Groq API call failed: %s", exc)
            raise RuntimeError(f"Groq generation failed: {exc}") from exc


class GeminiProvider(BaseLLMProvider):
    """LLM provider backed by Google Gemini's free-tier API.

    Uses the ``gemini-1.5-flash`` model — fast and free within quota.

    Args:
        api_key: Gemini API key. Defaults to GEMINI_API_KEY environment variable.
        model: Model identifier. Defaults to "gemini-1.5-flash".
    """

    DEFAULT_MODEL = "gemini-1.5-flash"

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
    ) -> None:
        """Initialize the Gemini client."""
        import google.generativeai as genai  # type: ignore

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY is not set in environment or .env file.")

        genai.configure(api_key=resolved_key)
        self.model_name = model or self.DEFAULT_MODEL
        self._genai = genai
        logger.info("GeminiProvider initialized with model: %s", self.model_name)

    def generate(
        self,
        messages: List[dict],
        temperature: float = 0.2,
        max_tokens: int = 1024,
    ) -> str:
        """Generate a response using the Gemini API.

        Converts OpenAI-style chat messages to Gemini's content format.
        System messages are prepended to the first user message.

        Args:
            messages: Chat messages in OpenAI format.
            temperature: Sampling temperature.
            max_tokens: Max output tokens.

        Returns:
            Model response text.

        Raises:
            RuntimeError: On API failure.
        """
        try:
            # Separate system message from conversation
            system_text = ""
            conversation = []
            for msg in messages:
                role = msg.get("role", "user")
                content = msg.get("content", "")
                if role == "system":
                    system_text = content
                elif role == "user":
                    # Prepend system instruction to first user message
                    if system_text:
                        content = f"{system_text}\n\n{content}"
                        system_text = ""  # Only prepend once
                    conversation.append({"role": "user", "parts": [content]})
                elif role == "assistant":
                    conversation.append({"role": "model", "parts": [content]})

            model = self._genai.GenerativeModel(
                model_name=self.model_name,
                generation_config=self._genai.types.GenerationConfig(
                    temperature=temperature,
                    max_output_tokens=max_tokens,
                ),
            )
            response = model.generate_content(conversation)
            return response.text or ""
        except Exception as exc:
            logger.error("Gemini API call failed: %s", exc)
            raise RuntimeError(f"Gemini generation failed: {exc}") from exc


def get_llm_provider(provider_name: Optional[str] = None) -> BaseLLMProvider:
    """Factory function: return the configured LLM provider.

    Reads LLM_PROVIDER from environment if ``provider_name`` is not given.
    Defaults to "groq".

    Args:
        provider_name: Override the provider ("groq" or "gemini").

    Returns:
        An initialized BaseLLMProvider subclass instance.

    Raises:
        ValueError: If the provider name is not recognized.
    """
    name = (provider_name or os.getenv("LLM_PROVIDER", "groq")).lower().strip()
    logger.info("Initializing LLM provider: %s", name)

    if name == "groq":
        return GroqProvider()
    elif name == "gemini":
        return GeminiProvider()
    else:
        raise ValueError(
            f"Unknown LLM_PROVIDER '{name}'. Supported values: 'groq', 'gemini'."
        )
