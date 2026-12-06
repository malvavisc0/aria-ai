"""Tests for per-user tool-state identity scoping.

The engine enters the requesting user for the duration of a turn; tools
that persist per-agent state resolve their namespace through
``effective_agent_id`` so multi-user deployments never share memory or
reasoning sessions, while single-user frontends keep the unscoped
namespace they always had.
"""

from aria.tools.identity import (
    effective_agent_id,
    get_current_user,
    reset_current_user,
    set_current_user,
)


def test_outside_a_turn_the_default_namespace_is_kept() -> None:
    assert get_current_user() is None
    assert effective_agent_id() == "aria"
    assert effective_agent_id("reasoning") == "reasoning"


def test_single_user_frontend_defaults_stay_unscoped() -> None:
    token = set_current_user("local")
    try:
        assert get_current_user() == "local"
        assert effective_agent_id() == "aria"
    finally:
        reset_current_user(token)
    assert get_current_user() is None


def test_multi_user_turns_get_a_dedicated_namespace() -> None:
    token = set_current_user("alice")
    try:
        assert effective_agent_id() == "aria::alice"
        assert effective_agent_id("reasoning") == "reasoning::alice"
    finally:
        reset_current_user(token)


def test_namespaces_of_different_users_do_not_collide() -> None:
    token = set_current_user("alice")
    try:
        alice = effective_agent_id()
    finally:
        reset_current_user(token)
    token = set_current_user("bob")
    try:
        bob = effective_agent_id()
    finally:
        reset_current_user(token)
    assert alice != bob


def test_reset_restores_the_previous_user() -> None:
    outer = set_current_user("alice")
    try:
        inner = set_current_user("bob")
        try:
            assert effective_agent_id() == "aria::bob"
        finally:
            reset_current_user(inner)
        assert effective_agent_id() == "aria::alice"
    finally:
        reset_current_user(outer)
