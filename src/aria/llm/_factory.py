"""Factory functions for constructing LLM clients, workflows, and memory."""

from typing import Any

import httpx
from chromadb.api import ClientAPI as ChromaClientAPI
from llama_index.core.agent.workflow import AgentWorkflow
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.memory import (
    BaseMemoryBlock,
    InsertMethod,
    Memory,
)
from llama_index.llms.openai_like import OpenAILike
from llama_index.vector_stores.chroma import ChromaVectorStore

from aria.agents import get_chatter_agent

from ._sanitize import SanitizedOpenAILike
from ._state import StatefulAgentWorkflow
from ._utils import get_instructions_extras
from .memory import IdempotentVectorMemoryBlock


def get_chat_llm(
    api_base: str,
    model: str = "",
    api_key: str = "sk-aria",
) -> OpenAILike:
    """Create the chat LLM client used by the application.

    Uses :class:`SanitizedOpenAILike` to sanitise malformed tool-call
    arguments before they reach the vLLM API, preventing 400 errors
    caused by invalid JSON in ``function.arguments``.

    Args:
        api_base: Base URL for the OpenAI-compatible API.
        model: Model name to send in API requests (e.g. ``"Lucy-128k-gguf"``).
        api_key: API key sent in ``Authorization: Bearer`` header.
            Must match the ``--api-key`` used to start the vLLM server.

    Returns:
        An :class:`OpenAILike` LLM instance configured to talk to
        ``api_base``.
    """
    from aria.config.api import Vllm as VllmConfig

    max_tokens = None
    if VllmConfig.max_tokens > -1:
        max_tokens = VllmConfig.max_tokens

    extra_body: dict = {
        "top_p": VllmConfig.top_p,
        "top_k": VllmConfig.top_k,
        "min_p": VllmConfig.min_p,
        "presence_penalty": VllmConfig.presence_penalty,
        "repetition_penalty": VllmConfig.repetition_penalty,
        "seed": VllmConfig.seed,
    }
    if VllmConfig.reasoning_effort:
        extra_body["reasoning_effort"] = VllmConfig.reasoning_effort

    llm = SanitizedOpenAILike(
        api_base=api_base,
        model=model,
        api_key=api_key,
        is_chat_model=True,
        is_function_calling_model=True,
        max_tokens=max_tokens,
        context_window=VllmConfig.chat_context_size,
        temperature=VllmConfig.temperature,
        reuse_client=True,
        async_http_client=httpx.AsyncClient(
            timeout=httpx.Timeout(300.0, connect=10.0),
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=5),
        ),
        additional_kwargs={"extra_body": extra_body},
    )

    return llm


def get_agent_workflow(llm: OpenAILike) -> AgentWorkflow:
    """Build the single-agent workflow used by the UI.

    Returns a :class:`StatefulAgentWorkflow` with the unified Aria agent
    as the sole agent. All tools are loaded from the centralized registry
    inside the agent factory — no specialist agents or handoffs.

    Args:
        llm: LLM instance used by the agent.

    Returns:
        A fully constructed :class:`AgentWorkflow`.
    """

    chatter = get_chatter_agent(
        llm=llm,
        extras=get_instructions_extras(agent_name="aria"),
    )

    workflow = StatefulAgentWorkflow(
        agents=[chatter],
        root_agent=chatter.name,
        # Pass None so setup_agent skips the DEFAULT_STATE_PROMPT injection
        # (the framework coerces None to a falsy {}, which skips the state
        # prompt guard).  reduce_state re-seeds a proper WorkflowState on
        # the first ToolCallResult via its `if not state:` fallback.
        initial_state=None,
    )
    return workflow


def get_default_memory(
    vector_db: ChromaClientAPI,
    embed_model: BaseEmbedding,
    thread_id: str,
    token_limit: int = 32768,
) -> Memory:
    """Create a Memory instance backed by a per-thread ChromaDB vector store.

    Uses a vector-retrieval-only memory block: the live ``Memory`` queue
    keeps the most recent turns as raw text, and older turns are
    flushed to Chroma where they are retrieved by semantic similarity
    when relevant to the current user message.

    The historical ``FactExtractionMemoryBlock`` was removed because
    its ``facts`` field is an in-process pydantic attribute that is
    discarded at shutdown — the 75% of flush time it spent running
    ``llm.achat`` per batch bought nothing that survived the process.
    See ``docs/fix-chat-resume-freeze.md`` (Fix 1c).

    Args:
        vector_db: ChromaDB client for the thread collection.
        embed_model: Embedding model for semantic search.
        thread_id: Thread ID used as ChromaDB collection name and session ID.
        token_limit: Total token budget for history + vector context.
            Default 32768 — leaves room for system prompt and tool schemas.

    Returns:
        A configured :class:`Memory` instance.
    """
    collection = vector_db.get_or_create_collection(thread_id)

    block = IdempotentVectorMemoryBlock(
        name="vector_memory",
        vector_store=ChromaVectorStore(chroma_collection=collection),
        embed_model=embed_model,
        similarity_top_k=3,
        retrieval_context_window=2,
        priority=2,
    )
    memory_blocks: list[BaseMemoryBlock] = [block]

    from aria.config.models import Embeddings as EmbeddingsConfig

    memory = Memory.from_defaults(
        session_id=thread_id,
        insert_method=InsertMethod.USER,
        memory_blocks=memory_blocks,
        token_limit=token_limit,
        chat_history_token_ratio=EmbeddingsConfig.chat_history_token_ratio,
        token_flush_size=EmbeddingsConfig.context_size,
    )

    return memory


def get_embeddings_model(
    model_name: str,
    device: str = "cpu",
    dtype: str | None = None,
    backend: str = "torch",
) -> BaseEmbedding:
    """Create the embeddings model used by the application.

    Loads the model in-process via HuggingFace transformers — no separate
    embedding server required.  The native tokenizer handles truncation
    automatically, so long inputs (e.g. tool outputs) never crash the
    embedding call.

    The ``transformers``/``torch`` import is deferred to this call so that
    processes which never embed (CLI help, tests, the API before the first
    turn) skip ~230 MB of import RSS. ``ARIA_EMBEDDINGS_QUERY_INSTRUCTION``
    is prepended to query embeddings for retrieval-trained models (BGE/E5).

    Args:
        model_name: HuggingFace model ID or local path.
        device: Device to run on (``"cpu"`` or ``"cuda"``). Aria's venv ships
            CPU-only torch (pinned via the ``[tool.uv]`` pytorch-cpu index in
            ``pyproject.toml``), so ``"cuda"`` will fail to find CUDA unless the
            venv is re-synced with a CUDA torch backend or embeddings are moved
            to an HTTP endpoint (``llama-index-embeddings-openai-like`` pointed
            at a vLLM ``/v1/embeddings`` server). See ``docs/plan-cpu-torch.md``.
        dtype: Override the model's inference dtype (``float32``, ``float16``,
            or ``bfloat16``). ``None`` reads ``ARIA_EMBEDDINGS_DTYPE``;
            ``auto`` keeps the dtype declared by the model.

    Returns:
        A LlamaIndex embedding instance.
    """
    from aria.config import get_optional_env

    query_instruction = get_optional_env("ARIA_EMBEDDINGS_QUERY_INSTRUCTION", "")
    if not query_instruction.strip():
        query_instruction = ""
    # Granite's English embedding model is symmetric and must not inherit
    # BGE's asymmetric query prefix.
    if "granite-embedding" in model_name.lower():
        query_instruction = ""
    resolved_backend = (backend or "torch").strip().lower()
    if resolved_backend == "onnx":
        from aria.config.models import Embeddings as EmbeddingsConfig

        from ._embeddings_onnx import FastEmbedEmbedding

        return FastEmbedEmbedding(
            model_name=model_name,
            cache_dir=EmbeddingsConfig.fastembed_cache,
            threads=EmbeddingsConfig.threads,
            batch_size=EmbeddingsConfig.batch_size,
            query_instruction=query_instruction,
            onnx_file=EmbeddingsConfig.onnx_file,
        )
    if resolved_backend not in {"torch", "hf", "huggingface"}:
        raise ValueError(
            f"Unknown ARIA_EMBEDDINGS_BACKEND '{backend}'. Use onnx or torch."
        )

    from llama_index.embeddings.huggingface import HuggingFaceEmbedding
    from transformers.utils import logging as _tf_logging

    _tf_logging.set_verbosity_error()
    _tf_logging.disable_progress_bar()

    embedding_kwargs: dict[str, Any] = {}
    resolved_dtype = dtype or get_optional_env("ARIA_EMBEDDINGS_DTYPE", "float32")
    resolved_dtype = resolved_dtype.strip().lower()
    if resolved_dtype not in ("", "auto", "default", "none"):
        import torch

        torch_dtype = getattr(torch, resolved_dtype, None)
        if not isinstance(torch_dtype, torch.dtype):
            raise ValueError(
                f"Unknown ARIA_EMBEDDINGS_DTYPE '{resolved_dtype}'. "
                "Use auto, float32, float16, or bfloat16."
            )
        embedding_kwargs["model_kwargs"] = {"dtype": torch_dtype}

    return HuggingFaceEmbedding(
        model_name=model_name,
        device=device,
        trust_remote_code=True,
        query_instruction=query_instruction or None,
        **embedding_kwargs,
    )
