"""Runtime state for the Aria assistant core.

The state is a process-wide singleton populated once by the lifecycle
``startup()`` function and consumed by the engine and every frontend.
It intentionally contains no UI objects.
"""

from __future__ import annotations

import asyncio
from typing import Any

from chromadb.api import ClientAPI
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.llms.openai_like import OpenAILike
from pydantic import BaseModel
from sqlalchemy import Engine

from aria.agents.prompt_enhancer import PromptEnhancerAgent
from aria.config.api import Vllm as VllmConfig
from aria.core.store.store import ConversationStore
from aria.server.vllm import VllmServerManager
from aria.server.voice import ParakeetManager, WhisperCppManager

ROOT_MESSAGE_TYPES = ["user_message", "assistant_message"]


class AppStateNotInitializedError(RuntimeError):
    """Raised when application state is accessed before startup completes."""

    def __init__(self, message: str = "AppState is not fully initialized") -> None:
        super().__init__(message)


_REQUIRED_FIELDS = (
    "llm",
    "embeddings",
    "vector_db",
    "agents_workflow",
    "db_engine",
)


class AppState(BaseModel):
    """Application-wide runtime state.

    Holds the LLM, embeddings, vector database, agent workflow, server
    managers, and the native conversation store.
    """

    model_config = {"arbitrary_types_allowed": True}

    llm: OpenAILike | None = None
    embeddings: BaseEmbedding | None = None
    vector_db: ClientAPI | None = None
    agents_workflow: AgentWorkflow | None = None
    prompt_enhancer: PromptEnhancerAgent | None = None
    vllm_manager: VllmServerManager | None = None
    # LightpandaManager stays ``Any``: importing it here would pull playwright
    # into every core import. The lifecycle module is its only consumer.
    browser_manager: Any = None
    voice_manager: WhisperCppManager | ParakeetManager | None = None
    db_engine: Engine | None = None
    store: ConversationStore | None = None
    vllm_adopted: bool = False
    # Context window (tokens) the chat endpoint actually serves, read from
    # its ``/models`` payload at startup. ``None`` when it advertised none.
    context_window: int | None = None
    digest_task: asyncio.Task[dict[str, Any]] | None = None
    startup_complete: bool = False
    startup_event: asyncio.Event = asyncio.Event()

    def is_initialized(self) -> bool:
        """Return True when every required subsystem is ready."""
        return (
            all(getattr(self, field) is not None for field in _REQUIRED_FIELDS)
            and self.startup_complete
        )

    def validate_initialized(self) -> None:
        """Raise :class:`AppStateNotInitializedError` when startup is incomplete."""
        if not self.is_initialized():
            missing = [f for f in _REQUIRED_FIELDS if getattr(self, f) is None]
            if not self.startup_complete:
                missing.append("startup_complete")
            raise AppStateNotInitializedError(f"Not initialized: {', '.join(missing)}")

    def served_context_window(self) -> int | None:
        """Return the window the chat endpoint serves, or the config fallback.

        Prefers the window recorded from the endpoint's ``/models`` payload
        at startup; ``CHAT_CONTEXT_SIZE`` is the launch-config fallback for
        when the endpoint advertised nothing.
        """
        return self.context_window or VllmConfig.chat_context_size


# NOTE: _state is a mutable singleton accessed from multiple async coroutines.
# This is safe under CPython's GIL given the startup-once pattern; revisit if
# true parallelism is introduced.
_state = AppState()


def get_state() -> AppState:
    """Return the process-wide :class:`AppState` singleton.

    Frontends (CLI, TUI, API) must use this accessor instead of importing
    the private ``_state`` attribute.
    """
    return _state
