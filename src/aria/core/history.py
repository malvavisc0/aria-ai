"""Chat-history sanitising and budget trimming.

Thread history helpers for the conversation store.
The functions enforce the structural invariants required by
OpenAI/Mistral-compatible chat templates. The store persists only user
and assistant rows (tool calls live in the ``tool_runs`` table), so the
sanitiser never sees tool-role messages or tool-call blocks.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

from llama_index.core.base.llms.types import ChatMessage, MessageRole

from aria.core.store.store import MessageRecord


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
        if prev is not None and prev.role == msg.role:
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


def _trim_history(
    messages: list[ChatMessage], drop_trailing_user: bool
) -> list[ChatMessage]:
    """Trim leading non-user and trailing incomplete messages in place."""
    while messages and messages[0].role != MessageRole.USER:
        messages.pop(0)

    while messages and drop_trailing_user and messages[-1].role == MessageRole.USER:
        messages.pop()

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
        _deduplicate_messages(chat_history),
        drop_trailing_user,
    )


def _last_user_assistant_pair(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Return the last user message and its immediate successor, if any."""
    for i in range(len(messages) - 1, -1, -1):
        if messages[i].role == MessageRole.USER:
            successor = messages[i + 1] if i + 1 < len(messages) else None
            if successor is None:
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
