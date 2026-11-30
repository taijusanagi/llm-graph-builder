"""LangChain chat model backed by the local Codex CLI app-server.

Each call runs one ephemeral Codex thread (see client.py). Messages are
flattened into a single transcript prompt. Structured output is prompt-based:
the JSON schema is appended to the prompt and the reply is parsed locally,
because the app-server exposes no tool-calling or JSON-mode controls.
"""

import json
import logging
import threading
from typing import Any, Optional

import json_repair
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.function_calling import convert_to_json_schema
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError

from src.codex.client import CodexClient

_ROLE_NAMES = {
    SystemMessage: "System",
    HumanMessage: "User",
    AIMessage: "Assistant",
}

# One app-server process per call; cap them across all model instances, since
# LLMGraphTransformer gathers every chunk at once.
_semaphores: dict[int, threading.BoundedSemaphore] = {}
_semaphores_lock = threading.Lock()


def _semaphore(limit: int) -> threading.BoundedSemaphore:
    with _semaphores_lock:
        if limit not in _semaphores:
            _semaphores[limit] = threading.BoundedSemaphore(limit)
        return _semaphores[limit]


def messages_to_prompt(messages: list[BaseMessage]) -> str:
    sections = []
    for message in messages:
        role = next(
            (name for cls, name in _ROLE_NAMES.items() if isinstance(message, cls)),
            message.type.capitalize(),
        )
        content = message.content
        if not isinstance(content, str):
            content = "\n".join(
                part if isinstance(part, str) else str(part.get("text", ""))
                for part in content
            )
        sections.append(f"[{role}]\n{content}")
    return "\n\n".join(sections)


class CodexStructuredOutputError(ValueError):
    """Codex reply could not be parsed into the requested schema."""


class ChatCodex(BaseChatModel):
    """Chat model that completes through a ChatGPT-subscription Codex login."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    model_name: str = Field(alias="model")
    codex_path: str = "codex"
    timeout: float = Field(default=300, gt=0, allow_inf_nan=False)
    max_concurrency: int = Field(default=4, ge=1)

    _client: CodexClient = PrivateAttr()

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        self._client = CodexClient(self.model_name, self.codex_path)

    @property
    def _llm_type(self) -> str:
        return "codex"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {"model_name": self.model_name}

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = messages_to_prompt(messages)
        with _semaphore(self.max_concurrency):
            text = self._client.complete(prompt, self.timeout)
        if stop:
            for token in stop:
                index = text.find(token)
                if index != -1:
                    text = text[:index]
        message = AIMessage(
            content=text, response_metadata={"model_name": self.model_name}
        )
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"model_name": self.model_name},
        )

    def with_structured_output(
        self,
        schema: Any,
        *,
        include_raw: bool = False,
        **kwargs: Any,
    ) -> Runnable:
        """Prompt-based structured output; `method` and similar kwargs are ignored."""
        json_schema = convert_to_json_schema(schema)
        is_pydantic = isinstance(schema, type) and issubclass(schema, BaseModel)
        schema_name = json_schema.get("title", "output")
        instruction = (
            "Respond with only a single JSON object that conforms to this JSON"
            " Schema. Do not wrap it in markdown fences or add commentary.\n"
            f"{json.dumps(json_schema)}"
        )

        def add_instruction(value: Any) -> list[BaseMessage]:
            messages = self._convert_input(value).to_messages()
            return [*messages, SystemMessage(content=instruction)]

        def parse(message: AIMessage) -> Any:
            data = json_repair.loads(message.content)
            if not isinstance(data, dict):
                raise CodexStructuredOutputError(
                    f"Codex did not return a JSON object: {str(message.content)[:200]}"
                )
            return schema.model_validate(data) if is_pydantic else data

        def with_raw(raw: AIMessage) -> dict[str, Any]:
            # Follow LangChain's include_raw contract: a schema mismatch is
            # reported, not raised, so one bad reply does not fail a whole
            # batch. The parsed JSON is exposed as a tool call so callers such
            # as LLMGraphTransformer can fall back to lenient parsing (it keeps
            # valid nodes/relationships and skips malformed ones).
            try:
                return {"raw": raw, "parsed": parse(raw), "parsing_error": None}
            except (CodexStructuredOutputError, ValidationError) as error:
                logging.warning(
                    "Codex structured output did not match %s; using lenient "
                    "fallback: %s",
                    schema_name,
                    str(error)[:500],
                )
                data = json_repair.loads(raw.content)
                if isinstance(data, dict):
                    raw = AIMessage(
                        content=raw.content,
                        response_metadata=raw.response_metadata,
                        tool_calls=[
                            {"name": schema_name, "args": data, "id": "codex-0"}
                        ],
                    )
                return {"raw": raw, "parsed": None, "parsing_error": error}

        def run(value: Any, config: Any = None) -> Any:
            raw = self.invoke(add_instruction(value), config=config)
            return with_raw(raw) if include_raw else parse(raw)

        async def arun(value: Any, config: Any = None) -> Any:
            raw = await self.ainvoke(add_instruction(value), config=config)
            return with_raw(raw) if include_raw else parse(raw)

        return RunnableLambda(run, afunc=arun, name="ChatCodexStructuredOutput")
