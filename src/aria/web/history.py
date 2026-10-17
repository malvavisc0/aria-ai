"""Chat-history helpers for the Aria web UI.

Sanitises, fingersprints, trims, and reconstructs LlamaIndex chat
history so it is valid for the OpenAI/Mistral API and fits the memory
token budget.
"""

from __future__ import annotations

from collections.abc import Callable

from llama_index.core.base.llms.types import (
    ChatMessage,
    MessageRole,
    ToolCallBlock,
)

from aria.web.state import ROOT_MESSAGE_TYPES


def _message_tool_call_count(msg: ChatMessage) -> int:
    """Return the number of tool calls advertised by an assistant message.

    LlamaIndex carries tool calls in two places (mirroring
    ``to_openai_message_dict``'s precedence): ``ToolCallBlock`` objects in
    ``msg.blocks`` (modern path) or ``additional_kwargs["tool_calls"]``
    (legacy/streaming path).  Blocks take precedence; the kwargs list is
    only consulted when no blocks are present.
    """
    block_calls = sum(1 for block in msg.blocks if isinstance(block, ToolCallBlock))
    if block_calls:
        return block_calls
    kwarg_calls = msg.additional_kwargs.get("tool_calls")
    if kwarg_calls:
        return len(kwarg_calls)
    return 0


def _is_tool_message(msg: ChatMessage) -> bool:
    """True if *msg* is a tool-result message (``role == TOOL``)."""
    return msg.role == MessageRole.TOOL


def _deduplicate_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Step 1: Collapse consecutive duplicate roles (keep last of each run).

    Never collapse tool messages or assistant-with-tool-call messages.
    """
    deduplicated: list[ChatMessage] = []
    for msg in messages:
        prev = deduplicated[-1] if deduplicated else None
        can_collapse = (
            prev is not None
            and prev.role == msg.role
            and not _is_tool_message(msg)
            and _message_tool_call_count(prev) == 0
            and _message_tool_call_count(msg) == 0
        )
        if can_collapse:
            deduplicated[-1] = msg  # replace — keep latest
        else:
            deduplicated.append(msg)
    return deduplicated


def _validate_tool_groups(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Step 2: Validate tool groups.

    Keep an assistant tool-call message only if exactly N matching tool
    messages follow it; drop orphan tool messages.
    """
    validated: list[ChatMessage] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]

        if _is_tool_message(msg):
            # Orphan tool message — drop.
            i += 1
            continue

        call_count = _message_tool_call_count(msg)
        if call_count > 0:
            # Gather the immediately following tool messages.
            j = i + 1
            tool_msgs: list[ChatMessage] = []
            while j < n and _is_tool_message(messages[j]):
                tool_msgs.append(messages[j])
                j += 1

            if len(tool_msgs) >= call_count:
                # Keep the assistant message plus exactly call_count tool
                # responses.
                validated.append(msg)
                validated.extend(tool_msgs[:call_count])
            # else: dangling/partial group — drop.
            i = j
            continue

        validated.append(msg)
        i += 1

    return validated


def _trim_history(
    messages: list[ChatMessage], drop_trailing_user: bool
) -> list[ChatMessage]:
    """Steps 3 & 4: Trim leading non-user and trailing incomplete.

    Drop leading messages until history starts with user.
    Drop trailing assistant with unfulfilled tool calls.
    Drop trailing user when drop_trailing_user is True.
    """
    # Step 3: Ensure it starts with a user message.
    while messages and messages[0].role != MessageRole.USER:
        messages.pop(0)

    # Step 4: Ensure it ends on a clean boundary.
    while messages:
        last = messages[-1]
        if _message_tool_call_count(last) > 0:
            messages.pop()
        elif drop_trailing_user and last.role == MessageRole.USER:
            messages.pop()
        else:
            break

    return messages


def _sanitize_chat_history(
    chat_history: list[ChatMessage],
    *,
    drop_trailing_user: bool = True,
) -> list[ChatMessage]:
    """Repair chat history so it is valid for the OpenAI/Mistral API.

    Mistral's chat template enforces a strict invariant: every assistant
    message that advertises ``N`` tool calls must be immediately followed
    by exactly ``N`` ``tool`` (result) messages, otherwise it raises
    ``InvalidMessageStructureException: Not the same number of function
    calls and responses``.  The OpenAI-compatible API additionally
    requires alternating ``user``/``assistant`` roles for plain turns.

    This helper enforces both invariants while being **tool-call aware**:

    1. Collapse consecutive duplicate roles (keep last of each run) — but
       never collapse ``tool`` messages (parallel tool calls legitimately
       produce several consecutive ``tool`` messages) and never collapse
       an assistant message that carries tool calls into an adjacent
       assistant message.
    2. Validate tool groups: for each assistant message advertising ``N``
       tool calls, consume the next ``N`` consecutive ``tool`` messages.
       If fewer than ``N`` follow (dangling/partial group left by a failed
       turn), drop the whole group.  Drop orphan ``tool`` messages that
       have no preceding assistant tool-call.
    3. Drop leading messages until the history starts with a ``user``
       message (without splitting a tool group).
    4. Drop a trailing incomplete tool group so the history ends on a
       clean boundary (assistant final answer or user message).  When
       *drop_trailing_user* is True (the pre-run path, where a new user
       message is about to be appended), a trailing ``user`` message is
       also removed so the next turn maintains alternation.  When False
       (the resume/restore path), a trailing ``user`` is kept so the
       user's last message is not silently lost from context.

    Args:
        chat_history: Raw chat messages (may have consecutive duplicates
            and/or unbalanced tool sequences).
        drop_trailing_user: If True, drop a trailing ``user`` message so
            the next appended user message alternates correctly.  Pass
            False when restoring history for resume, where there is no
            immediate follow-up user message.

    Returns:
        A sanitised list whose tool-call/response counts are balanced and
        whose plain turns alternate ``user → assistant``.
    """
    if not chat_history:
        return chat_history

    # Process through the pipeline
    step1 = _deduplicate_messages(chat_history)
    step2 = _validate_tool_groups(step1)
    step3 = _trim_history(step2, drop_trailing_user)

    return step3


def _history_fingerprint(messages: list) -> int:
    """Stable hash of a chat-history list for change detection.

    Comparing fingerprints (instead of ``len``) catches in-place rewrites
    that preserve message count — a length-only check would silently skip
    a repair in that case.
    """
    h = 0
    for m in messages:
        role = getattr(m, "role", None)
        role_name = getattr(role, "value", role)
        content = getattr(m, "content", "") or ""
        h ^= hash((role_name, content))
    return h


def _last_user_assistant_pair(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Return the last ``user`` message and whatever follows it.

    Used as a fallback by ``_trim_to_budget`` when the budget is so
    small that the backward walk only collected assistant messages
    (which are then dropped to enforce the user-first constraint).
    Guarantees at least one turn survives so resume never leaves
    memory empty.
    """
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == MessageRole.USER:
            return messages[i : i + 2]
    return messages[-1:] if messages else []


def _trim_to_budget(
    messages: list[ChatMessage],
    budget: int,
    token_counter: Callable[[ChatMessage], int],
) -> list[ChatMessage]:
    """Keep only the newest tail of *messages* that fits within *budget* tokens.

    Walks from the newest message backwards and keeps messages whose
    cumulative token count stays within *budget*.  Two constraints from
    ``Memory._manage_queue`` are enforced so the result is safe to feed
    straight into ``Memory.aset``:

    1. The returned list must start with a ``user`` message.
    2. The trailing ``user → assistant`` pair is kept even when it
       pushes the tail over the budget, so the newest user turn is
       never silently lost.

    A single message larger than the budget is kept so nothing
    disappears.

    *token_counter* should be the live memory's ``_estimate_token_count``
    so no second tokenizer is constructed.

    Returns a fresh list; *messages* is not mutated.
    """
    tail: list[ChatMessage] = []
    running = 0
    for msg in reversed(messages):
        msg_tok = token_counter(msg)
        if running + msg_tok > budget and tail:
            break
        running += msg_tok
        tail.append(msg)
    if not tail:
        return []

    # Drop trailing non-user messages so the result starts with a user turn.
    while tail and tail[-1].role != MessageRole.USER:
        tail.pop()
    if not tail:
        # The newest messages were all assistant and exceeded the budget.
        # Force-include the last user→assistant pair so the newest turn
        # is never silently lost, even if it exceeds the budget.
        return _last_user_assistant_pair(messages)

    return list(reversed(tail))


def _collect_conversation_steps(chat_steps: list) -> list:
    conversation = [m for m in chat_steps if m.get("type") in ROOT_MESSAGE_TYPES]
    conversation.sort(
        key=lambda message_step: (
            message_step.get("createdAt") or message_step.get("created_at") or "",
            message_step.get("id") or "",
        )
    )
    return conversation


def _step_to_chat_message(step) -> ChatMessage | None:
    if step.get("isError"):
        return None
    content = step.get("output", "")
    if not content:
        return None
    role = (
        MessageRole.USER
        if step.get("type") == "user_message"
        else MessageRole.ASSISTANT
    )
    return ChatMessage(role=role, content=content)
