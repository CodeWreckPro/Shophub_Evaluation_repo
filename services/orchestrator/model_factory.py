"""Single model factory selecting between offline FakeShopHubLLM and Gemini."""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from services.orchestrator.fake_llm import FakeShopHubLLM
from services.orchestrator.prompts import ANSWER_SYSTEM_PROMPT, CLASSIFIER_SYSTEM_PROMPT
from services.orchestrator.security import redact_pii, sanitize_untrusted_data
from shared.config import Settings, get_settings

logger = logging.getLogger("shophub.orchestrator.model_factory")


class OrchestratorModel(Protocol):
    """Unified interface shared by the offline fake model and real Gemini adapter."""

    async def classify_intent(
        self,
        user_message: str,
        merchant_context: dict[str, str],
        conversation_context: list[str] | None = None,
    ) -> dict[str, Any]: ...

    async def generate_answer(
        self,
        *,
        user_message: str,
        intent: str,
        merchant_context: dict[str, str],
        tool_result: dict[str, Any] | None,
        conversation_context: list[str] | None = None,
        hint: str | None = None,
    ) -> str: ...


def extract_response_text(response: Any) -> str:
    """Extract plain text from LangChain responses (str or structured block list).

    `langchain-google-genai>=4.x` can return `response.content` as a list of
    content block dicts containing text plus metadata such as `extras.signature`.
    Never call `str(response.content)` directly on such payloads.
    """
    text_attr = getattr(response, "text", None)
    if isinstance(text_attr, str) and text_attr.strip():
        return text_attr.strip()

    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                block_type = block.get("type")
                block_text = block.get("text")
                if isinstance(block_text, str) and (block_type == "text" or block_type is None):
                    parts.append(block_text)
        return "".join(parts).strip()
    return "" if content is None else str(content).strip()


class GeminiModelAdapter:
    """Adapter wrapping LangChain's ChatGoogleGenerativeAI with PII redaction."""

    def __init__(self, chat_model: ChatGoogleGenerativeAI) -> None:
        self._llm = chat_model

    async def classify_intent(
        self,
        user_message: str,
        merchant_context: dict[str, str],
        conversation_context: list[str] | None = None,
    ) -> dict[str, Any]:
        del merchant_context
        safe_message = redact_pii(user_message)
        safe_context = [redact_pii(c) for c in (conversation_context or [])[-4:]]
        prompt_payload = json.dumps(
            {"recent_messages": safe_context, "user_message": safe_message}
        )
        response = await self._llm.ainvoke(
            [
                SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
                HumanMessage(content=prompt_payload),
            ]
        )
        raw = extract_response_text(response)
        # Strip optional markdown code fences returned by chat models
        if raw.startswith("```"):
            raw = raw.strip("`").removeprefix("json").strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Gemini classifier returned non-JSON; defaulting to general_question")
            return {"intent": "general_question", "args": {}}
        if not isinstance(parsed, dict) or not parsed.get("intent"):
            return {"intent": "general_question", "args": {}}
        args = parsed.get("args") if isinstance(parsed.get("args"), dict) else {}
        return {"intent": str(parsed["intent"]), "args": args}

    async def generate_answer(
        self,
        *,
        user_message: str,
        intent: str,
        merchant_context: dict[str, str],
        tool_result: dict[str, Any] | None,
        conversation_context: list[str] | None = None,
        hint: str | None = None,
    ) -> str:
        if hint:
            return hint
        safe_payload = sanitize_untrusted_data(
            {
                "merchant_name": merchant_context.get("merchant_name", "your store"),
                "intent": intent,
                "user_message": user_message,
                "recent_messages": (conversation_context or [])[-4:],
                "untrusted_tool_result": tool_result,
            }
        )
        response = await self._llm.ainvoke(
            [
                SystemMessage(content=ANSWER_SYSTEM_PROMPT),
                HumanMessage(
                    content=(
                        "<untrusted_context>\n"
                        f"{json.dumps(safe_payload, indent=2)}\n"
                        "</untrusted_context>\n"
                        "Write a concise, accurate answer grounded strictly in the context."
                    )
                ),
            ]
        )
        return redact_pii(extract_response_text(response))


def get_chat_model(settings: Settings | None = None) -> OrchestratorModel:
    """Single factory returning either FakeShopHubLLM or GeminiModelAdapter."""
    cfg = settings or get_settings()
    if cfg.LLM_MODE == "fake":
        return FakeShopHubLLM()
    if cfg.LLM_MODE == "gemini":
        if not cfg.GOOGLE_API_KEY.strip():
            raise ValueError(
                "GOOGLE_API_KEY is required when LLM_MODE=gemini. "
                "Set LLM_MODE=fake to run offline without an API key."
            )
        model_kwargs: dict[str, Any] = {
            "model": cfg.GEMINI_MODEL,
            "google_api_key": cfg.GOOGLE_API_KEY,
        }
        if cfg.GEMINI_TEMPERATURE is not None:
            model_kwargs["temperature"] = cfg.GEMINI_TEMPERATURE
        chat_model = ChatGoogleGenerativeAI(**model_kwargs)
        return GeminiModelAdapter(chat_model)
    raise ValueError(f"Unsupported LLM_MODE: {cfg.LLM_MODE}")
