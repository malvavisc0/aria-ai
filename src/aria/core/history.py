"""Chat-history sanitising and budget trimming.

Thread history helpers for the conversation store.
The functions enforce the structural invariants required by
OpenAI/Mistral-compatible chat templates.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from llama_index.core.base.llms.types import (
    ChatMessage,
    MessageRole,
    ToolCallBlock,
)

from aria.core.store.store import MessageRecord


def _message_tool_call_count(msg: ChatMessage) -> int:
    """Return the number of tool calls advertised by an assistant message."""
    block_calls = sum(1 for block in msg.blocks if isinstance(block, ToolCallBlock))
    if block_calls:
        return block_calls
    kwarg_calls = msg.additional_kwargs.get("tool_calls")
    if kwarg_calls:
        return len(kwarg_calls)
    return 0


def _is_tool_message(msg: ChatMessage) -> bool:
    return msg.role == MessageRole.TOOL


def _deduplicate_messages(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Collapse consecutive duplicate roles, keeping the last of each run.

    A steered mid-turn user message is an extra USER message that the
    model needs to keep together with the original request: when either
    side of a consecutive USER pair is marked ``steered``, their text is
    merged instead of dropping the earlier message.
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
        if can_collapse and prev is not None:
            if msg.role == MessageRole.USER and (
                prev.additional_kwargs.get("steered")
                or msg.additional_kwargs.get("steered")
            ):
                merged = ChatMessage(
                    role=MessageRole.USER,
                    content=f"{prev.content}\n\n{msg.content}",
                    additional_kwargs={"steered": True},
                )
                deduplicated[-1] = merged
            else:
                deduplicated[-1] = msg
        else:
            deduplicated.append(msg)
    return deduplicated


def _validate_tool_groups(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Keep assistant tool-call groups only when every call has a result."""
    validated: list[ChatMessage] = []
    i = 0
    n = len(messages)
    while i < n:
        msg = messages[i]
        if _is_tool_message(msg):
            i += 1
            continue

        call_count = _message_tool_call_count(msg)
        if call_count > 0:
            j = i + 1
            tool_msgs: list[ChatMessage] = []
            while j < n and _is_tool_message(messages[j]):
                tool_msgs.append(messages[j])
                j += 1
            if len(tool_msgs) >= call_count:
                validated.append(msg)
                validated.extend(tool_msgs[:call_count])
            i = j
            continue

        validated.append(msg)
        i += 1

    return validated


def _trim_history(
    messages: list[ChatMessage], drop_trailing_user: bool
) -> list[ChatMessage]:
    """Trim leading non-user and trailing incomplete messages in place."""
    while messages and messages[0].role != MessageRole.USER:
        messages.pop(0)

    while messages:
        last = messages[-1]
        if _message_tool_call_count(last) > 0 or (
            drop_trailing_user and last.role == MessageRole.USER
        ):
            messages.pop()
        else:
            break

    return messages


def _sanitize_chat_history(
    chat_history: list[ChatMessage],
    *,
    drop_trailing_user: bool = True,
) -> list[ChatMessage]:
    """Repair chat history for OpenAI/Mistral-compatible chat templates."""
    if not chat_history:
        return chat_history
    return _trim_history(
        _validate_tool_groups(_deduplicate_messages(chat_history)),
        drop_trailing_user,
    )


def _last_user_assistant_pair(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Return the last user message and its immediate successor.

    An assistant message that advertises tool calls is only structurally
    valid when its tool results follow, which a two-message pair can never
    provide — such a successor is dropped so the chat-template invariant
    holds even on the budget-fallback path.
    """
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == MessageRole.USER:
            successor = messages[i + 1] if i + 1 < len(messages) else None
            if successor is None or _message_tool_call_count(successor) > 0:
                return [messages[i]]
            return [messages[i], successor]
    return messages[-1:] if messages else []


def _trim_to_budget(
    messages: list[ChatMessage],
    budget: int,
    token_counter: Callable[[ChatMessage], int],
) -> list[ChatMessage]:
    """Keep the newest tail that fits *budget*, starting with a user turn."""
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

    while tail and tail[-1].role != MessageRole.USER:
        tail.pop()
    if not tail:
        return _last_user_assistant_pair(messages)

    return list(reversed(tail))


def messages_to_chat_history(
    messages: Iterable[MessageRecord],
    *,
    drop_trailing_user: bool = True,
) -> list[ChatMessage]:
    """Convert persisted messages to sanitised LlamaIndex chat history."""
    raw: list[ChatMessage] = []
    for message in messages:
        if not message.content:
            continue
        if message.metadata.get("error"):
            continue
        role = MessageRole.USER if message.role == "user" else MessageRole.ASSISTANT
        kwargs = {"steered": True} if message.metadata.get("steered") else {}
        raw.append(
            ChatMessage(role=role, content=message.content, additional_kwargs=kwargs)
        )
    return _sanitize_chat_history(raw, drop_trailing_user=drop_trailing_user)
