"""Tests for the headless FastAPI service.

Covers auth fail-closed behavior (503 without a configured token, 401 for
missing/wrong/non-ASCII credentials), thread CRUD, and the SSE contract
including sanitized engine failures. Engines and stores are fakes — no
network, no subprocesses, no model calls (§10).
"""

from __future__ import annotations

import json
from collections.abc import AsyncGenerator
from typing import Any

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from aria.api.server import app
from aria.core.events import (
    AnswerDelta,
    TurnEvent,
    TurnFinished,
    TurnRequest,
    TurnStarted,
)
from aria.core.state import get_state
from aria.core.store.store import ConversationStore


async def _noop(**_kwargs: object) -> None:
    """Stand-in for lifecycle startup/shutdown inside the TestClient."""
    return None


def _client(
    monkeypatch: pytest.MonkeyPatch,
    *,
    token: str | None = "secret",
) -> TestClient:
    """Return a TestClient over a fresh in-memory store.

    Auth is made deterministic first: host or .env-loaded tokens are
    cleared, then the caller's token is set explicitly. ``token=None``
    leaves the API unconfigured for the fail-closed tests.
    """
    monkeypatch.delenv("ARIA_API_TOKEN", raising=False)
    monkeypatch.delenv("ARIA_AUTH_SECRET", raising=False)
    if token is not None:
        monkeypatch.setenv("ARIA_API_TOKEN", token)
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    store = ConversationStore(engine=engine)
    store.initialize()
    monkeypatch.setattr(get_state(), "store", store)
    monkeypatch.setattr(get_state(), "startup_complete", True)
    monkeypatch.setattr("aria.api.server.startup", _noop)
    monkeypatch.setattr("aria.api.server.shutdown", _noop)
    return TestClient(app)


def _auth(token: str = "secret") -> dict[str, str]:
    """Return a valid Authorization header for the configured token."""
    return {"Authorization": f"Bearer {token}"}


def _sse_events(body: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse an SSE body into ``(event, payload)`` pairs in wire order."""
    events: list[tuple[str, dict[str, Any]]] = []
    name = ""
    for line in body.splitlines():
        if line.startswith("event: "):
            name = line.removeprefix("event: ")
        elif line.startswith("data: "):
            events.append((name, json.loads(line.removeprefix("data: "))))
    return events


class _FakeEngine:
    """Deterministic ConversationEngine double; never touches the network."""

    def __init__(self, _store: object) -> None:
        pass

    async def run_turn(self, request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield TurnStarted(
            thread_id=request.thread_id,
            user_message_id="user-message",
            assistant_message_id="assistant-message",
        )
        yield AnswerDelta(text="Hello")
        yield TurnFinished(
            thread_id=request.thread_id,
            assistant_message_id="assistant-message",
            answer_text="Hello",
        )

    async def close(self) -> None:
        return None


class _ExplodingEngine:
    """ConversationEngine double whose stream dies with an internal error."""

    def __init__(self, _store: object) -> None:
        pass

    async def run_turn(self, request: TurnRequest) -> AsyncGenerator[TurnEvent, None]:
        yield AnswerDelta(text="partial")
        raise RuntimeError("internal detail that must not leak: hunter2")

    async def close(self) -> None:
        return None


def _make_thread(client: TestClient) -> str:
    """Create a thread through the API and return its id."""
    created = client.post("/v1/threads", json={}, headers=_auth())
    assert created.status_code == 200
    return created.json()["id"]


def test_health_is_unauthenticated(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_thread_crud(monkeypatch: pytest.MonkeyPatch) -> None:
    with _client(monkeypatch) as client:
        created = client.post(
            "/v1/threads", json={"title": "Research"}, headers=_auth()
        )
        assert created.status_code == 200
        thread_id = created.json()["id"]

        listed = client.get("/v1/threads", headers=_auth())
        assert listed.status_code == 200
        assert [item["id"] for item in listed.json()] == [thread_id]

        fetched = client.get(f"/v1/threads/{thread_id}", headers=_auth())
        assert fetched.status_code == 200
        assert fetched.json()["title"] == "Research"
        assert fetched.json()["messages"] == []

        deleted = client.delete(f"/v1/threads/{thread_id}", headers=_auth())
        assert deleted.status_code == 204
        assert (
            client.get(f"/v1/threads/{thread_id}", headers=_auth()).status_code == 404
        )


def test_get_thread_returns_structured_404_for_unknown_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch) as client:
        response = client.get("/v1/threads/does-not-exist", headers=_auth())

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "thread_not_found"


def test_missing_token_returns_structured_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch) as client:
        response = client.get("/v1/threads")

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_wrong_token_returns_structured_401(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch) as client:
        response = client.get("/v1/threads", headers=_auth("wrong"))

    assert response.status_code == 401
    assert response.json()["error"]["code"] == "unauthorized"


def test_non_ascii_authorization_header_returns_401_not_500(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # httpx refuses non-ASCII str header values, so send the raw bytes a
    # hostile client would put on the wire; Starlette decodes them latin-1
    # into a non-ASCII str on the server side.
    non_ascii_header = [(b"authorization", "Bearer tökent".encode())]
    with _client(monkeypatch) as client:
        response = client.get("/v1/threads", headers=non_ascii_header)

    assert response.status_code == 401


def test_protected_endpoints_fail_closed_without_configured_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch, token=None) as client:
        responses = [
            client.get("/v1/threads"),
            client.post("/v1/threads", json={}),
            client.get("/v1/threads/some-id"),
            client.delete("/v1/threads/some-id"),
            client.post("/v1/threads/some-id/messages", json={"text": "hi"}),
        ]
        for response in responses:
            assert response.status_code == 503
            body = response.json()["error"]
            assert body["code"] == "auth_not_configured"
            assert "ARIA_API_TOKEN" in body["how_to_fix"]
        # Liveness stays open: probes must not require credentials.
        assert client.get("/health").status_code == 200


def test_auth_secret_is_used_when_api_token_is_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch, token=None) as client:
        monkeypatch.setenv("ARIA_AUTH_SECRET", "shared-secret")
        assert client.get("/v1/threads").status_code == 401
        ok = client.get("/v1/threads", headers=_auth("shared-secret"))
        assert ok.status_code == 200


def test_api_token_takes_precedence_over_auth_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with _client(monkeypatch) as client:
        monkeypatch.setenv("ARIA_AUTH_SECRET", "shared-secret")
        rejected = client.get("/v1/threads", headers=_auth("shared-secret"))
        assert rejected.status_code == 401
        assert client.get("/v1/threads", headers=_auth()).status_code == 200


def test_sse_streams_events_in_order(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aria.api.server.ConversationEngine", _FakeEngine)
    monkeypatch.setattr(get_state(), "agents_workflow", object())
    with _client(monkeypatch) as client:
        thread_id = _make_thread(client)
        response = client.post(
            f"/v1/threads/{thread_id}/messages",
            json={"text": "hi"},
            headers=_auth(),
        )

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert [name for name, _payload in events] == [
        "TurnStarted",
        "AnswerDelta",
        "TurnFinished",
    ]
    assert events[1][1]["text"] == "Hello"
    assert events[2][1]["answer_text"] == "Hello"


def test_sse_engine_failure_emits_sanitized_error_event(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr("aria.api.server.ConversationEngine", _ExplodingEngine)
    monkeypatch.setattr(get_state(), "agents_workflow", object())
    with _client(monkeypatch) as client:
        thread_id = _make_thread(client)
        response = client.post(
            f"/v1/threads/{thread_id}/messages",
            json={"text": "hi"},
            headers=_auth(),
        )

    assert response.status_code == 200
    events = _sse_events(response.text)
    assert [name for name, _payload in events] == ["AnswerDelta", "error"]
    error = events[-1][1]["error"]
    assert error["code"] == "turn_failed"
    assert error["message"]
    assert error["how_to_fix"]
    # The raw exception must never reach the client.
    assert "RuntimeError" not in response.text
    assert "hunter2" not in response.text


def test_user_header_with_namespace_separator_is_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """'::' forges tool-state namespaces (effective_agent_id) — reject it."""
    with _client(monkeypatch) as client:
        response = client.get(
            "/v1/threads",
            headers={**_auth(), "x-aria-user": "aria::victim"},
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_user"


def test_threads_are_isolated_per_user_header(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A second x-aria-user never sees the first user's threads."""
    with _client(monkeypatch) as client:
        created = client.post(
            "/v1/threads", json={}, headers={**_auth(), "x-aria-user": "alice"}
        )
        assert created.status_code == 200
        thread_id = created.json()["id"]

        other = client.get("/v1/threads", headers={**_auth(), "x-aria-user": "bob"})
        assert other.status_code == 200
        assert other.json() == []

        forbidden = client.get(
            f"/v1/threads/{thread_id}", headers={**_auth(), "x-aria-user": "bob"}
        )
        assert forbidden.status_code == 404


def test_steer_queues_into_active_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    from aria.core.steering import (
        SteeringInbox,
        register_active_inbox,
        unregister_active_inbox,
    )

    monkeypatch.setattr(get_state(), "agents_workflow", object())
    with _client(monkeypatch) as client:
        thread_id = _make_thread(client)
        inbox = SteeringInbox()
        register_active_inbox(thread_id, inbox)
        try:
            response = client.post(
                f"/v1/threads/{thread_id}/messages",
                json={"text": "change course", "steer": True},
                headers=_auth(),
            )
        finally:
            unregister_active_inbox(thread_id, inbox)

    assert response.status_code == 202
    assert response.json() == {"steered": True}
    assert inbox.drain() == ["change course"]


def test_steer_without_active_turn_returns_409(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(get_state(), "agents_workflow", object())
    with _client(monkeypatch) as client:
        thread_id = _make_thread(client)
        response = client.post(
            f"/v1/threads/{thread_id}/messages",
            json={"text": "change course", "steer": True},
            headers=_auth(),
        )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "no_active_turn"


def test_steer_rejects_attachments(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setattr(get_state(), "agents_workflow", object())
    attachment = tmp_path / "note.txt"
    attachment.write_text("hi")
    with _client(monkeypatch) as client:
        thread_id = _make_thread(client)
        response = client.post(
            f"/v1/threads/{thread_id}/messages",
            json={
                "text": "change course",
                "steer": True,
                "attachments": [str(attachment)],
            },
            headers=_auth(),
        )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "attachments_not_supported"


def test_message_while_turn_in_progress_returns_409(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(get_state(), "agents_workflow", object())
    monkeypatch.setattr("aria.api.server.is_turn_active", lambda _thread_id: True)
    with _client(monkeypatch) as client:
        thread_id = _make_thread(client)
        response = client.post(
            f"/v1/threads/{thread_id}/messages",
            json={"text": "second"},
            headers=_auth(),
        )

    assert response.status_code == 409
    assert response.json()["error"]["code"] == "turn_in_progress"
