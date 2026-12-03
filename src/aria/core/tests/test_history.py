"""Tests for chat-history sanitising, fingerprinting, and trimming."""

from __future__ import annotations

from llama_index.core.base.llms.types import ChatMessage, MessageRole

from aria.core.history import (
    _history_fingerprint,
    _sanitize_chat_history,
    _trim_to_budget,
    messages_to_chat_history,
)
from aria.core.store.store import MessageRecord


def _msg(role: MessageRole, content: str) -> ChatMessage:
    return ChatMessage(role=role, content=content)


def _record(role: str, content: str, **metadata: object) -> MessageRecord:
    return MessageRecord(
        id=f"{role}-{abs(hash(content))}",
        conversation_id="t1",
        role=role,
        content=content,
        created_at="2026-01-01T00:00:00Z",
        metadata=dict(metadata),
    )


class TestSanitizeChatHistory:
    """``_sanitize_chat_history`` — template-invariant repairs."""

    def test_drops_leading_non_user_messages(self) -> None:
        history = [
            _msg(MessageRole.ASSISTANT, "hi there"),
            _msg(MessageRole.USER, "hello"),
            _msg(MessageRole.ASSISTANT, "hey"),
        ]

        sanitized = _sanitize_chat_history(history)

        assert [m.role for m in sanitized] == [MessageRole.USER, MessageRole.ASSISTANT]

    def test_collapses_consecutive_duplicate_roles(self) -> None:
        history = [
            _msg(MessageRole.USER, "one"),
            _msg(MessageRole.USER, "two"),
            _msg(MessageRole.ASSISTANT, "answer"),
        ]

        sanitized = _sanitize_chat_history(history)

        assert [m.content for m in sanitized] == ["two", "answer"]

    def test_drop_trailing_user_keeps_tail(self) -> None:
        history = [
            _msg(MessageRole.USER, "question"),
            _msg(MessageRole.ASSISTANT, "answer"),
            _msg(MessageRole.USER, "unanswered"),
        ]

        kept = _sanitize_chat_history(history, drop_trailing_user=True)
        dropped = _sanitize_chat_history(history, drop_trailing_user=False)

        assert [m.content for m in kept] == ["question", "answer"]
        assert [m.content for m in dropped][-1] == "unanswered"

    def test_empty_history_returns_empty(self) -> None:
        assert _sanitize_chat_history([]) == []


class TestHistoryFingerprint:
    """``_history_fingerprint`` — stable change detection."""

    def test_identical_lists_share_fingerprint(self) -> None:
        a = [_msg(MessageRole.USER, "x"), _msg(MessageRole.ASSISTANT, "y")]
        b = [_msg(MessageRole.USER, "x"), _msg(MessageRole.ASSISTANT, "y")]

        assert _history_fingerprint(a) == _history_fingerprint(b)

    def test_content_change_alters_fingerprint(self) -> None:
        a = [_msg(MessageRole.USER, "x")]
        b = [_msg(MessageRole.USER, "z")]

        assert _history_fingerprint(a) != _history_fingerprint(b)


class TestTrimToBudget:
    """``_trim_to_budget`` — newest tail within a token budget."""

    @staticmethod
    def _flat_counter(_msg: ChatMessage) -> int:
        return 1

    def test_keeps_newest_tail_starting_with_user(self) -> None:
        history = [
            _msg(MessageRole.USER, "1"),
            _msg(MessageRole.ASSISTANT, "2"),
            _msg(MessageRole.USER, "3"),
            _msg(MessageRole.ASSISTANT, "4"),
        ]

        trimmed = _trim_to_budget(history, 2, self._flat_counter)

        assert [m.content for m in trimmed] == ["3", "4"]

    def test_tail_without_user_falls_back_to_last_pair(self) -> None:
        history = [
            _msg(MessageRole.USER, "1"),
            _msg(MessageRole.ASSISTANT, "2"),
            _msg(MessageRole.ASSISTANT, "3"),
        ]

        trimmed = _trim_to_budget(history, 1, self._flat_counter)

        # The 1-message tail ends on an assistant message, so the trim walks
        # back to the last user/assistant pair instead.
        assert [m.content for m in trimmed] == ["1", "2"]

    def test_zero_budget_still_keeps_one_message(self) -> None:
        history = [_msg(MessageRole.USER, "1")]

        # With an empty tail the first message is admitted regardless of the
        # budget — a resume never starts from nothing.
        trimmed = _trim_to_budget(history, 0, self._flat_counter)

        assert [m.content for m in trimmed] == ["1"]


class TestMessagesToChatHistory:
    """``messages_to_chat_history`` — persisted rows to chat history."""

    def test_maps_roles_and_skips_failed_messages(self) -> None:
        records = [
            _record("user", "hello"),
            _record("assistant", "partial", error="timeout"),
            _record("assistant", "world"),
        ]

        history = messages_to_chat_history(records, drop_trailing_user=False)

        assert [m.content for m in history] == ["hello", "world"]

    def test_empty_content_rows_are_skipped(self) -> None:
        records = [_record("user", ""), _record("assistant", "answer")]

        # The lone assistant message is trimmed by the sanitize step (a
        # history must start with a user turn), so the result is empty.
        history = messages_to_chat_history(records, drop_trailing_user=False)

        assert history == []
