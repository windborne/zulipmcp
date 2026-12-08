"""With an agent key the account posts as its human, so only actor-tagged messages are its own.

Stock sessions (no ``agent_key`` on /users/me) keep treating every message from
the account's id as its own.
"""
import importlib
from typing import Any

import pytest

from zulipmcp import core

mcp = importlib.import_module("zulipmcp.mcp")

ME, OTHER = 7, 8
ACTOR = {"name": "Helper", "model": "model-x"}
HUMAN = {"id": 1, "sender_id": ME}  # the human typing as themselves
AGENT = {"id": 2, "sender_id": ME, "actor": ACTOR}  # this agent
PEER = {"id": 3, "sender_id": OTHER}


class FakeClient:
    def __init__(self, message: dict | None = None) -> None:
        self.message = message or {}

    def get_messages(self, request: dict) -> dict:
        return {"result": "success", "messages": [dict(m) for m in (PEER, AGENT, HUMAN)]}

    def call_endpoint(self, **_: Any) -> dict:
        return {"result": "success", "message": self.message}


@pytest.fixture(autouse=True)
def readable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(core, "is_private_stream_allowed", lambda stream: True)
    monkeypatch.setattr(core, "is_stream_private", lambda stream: False)


@pytest.mark.parametrize(("agent_key", "own"), [(False, [1, 2]), (True, [2])])
def test_is_own_message(agent_key: bool, own: list[int]) -> None:
    assert [m["id"] for m in (HUMAN, AGENT, PEER) if core.is_own_message(m, ME, agent_key)] == own
    assert not core.is_own_message(PEER, None, agent_key)


@pytest.mark.parametrize(("agent_key", "kept"), [(False, [3]), (True, [1, 3])])
def test_fetch_new_messages_keeps_the_human(monkeypatch: pytest.MonkeyPatch,
                                            agent_key: bool, kept: list[int]) -> None:
    monkeypatch.setattr(core, "get_client", lambda: FakeClient())
    got = core.fetch_new_messages("s", "t", 0, ME, agent_key)
    assert [m["id"] for m in got] == kept


def _stop(user_id: int) -> dict:
    return {"op": "add", "emoji_name": "stop_sign", "user_id": user_id, "message_id": 9}


@pytest.mark.parametrize(("agent_key", "message", "reactor", "dismissed"), [
    (False, {"sender_id": ME}, OTHER, True),
    (False, {"sender_id": ME}, ME, False),  # the bot's own reaction
    (False, {"sender_id": OTHER}, OTHER, False),
    (True, {"sender_id": ME, "actor": ACTOR}, ME, True),  # the human stopping their agent
    (True, {"sender_id": ME, "actor": ACTOR}, OTHER, True),
    (True, {"sender_id": ME}, ME, False),  # the human's own message isn't the agent's
])
def test_dismiss_reaction(monkeypatch: pytest.MonkeyPatch, agent_key: bool, message: dict,
                          reactor: int, dismissed: bool) -> None:
    monkeypatch.setattr(core, "get_client", lambda: FakeClient(message))
    assert core.is_dismiss_reaction(_stop(reactor), ME, agent_key=agent_key) is dismissed


@pytest.mark.parametrize(("agent_key", "dismissed"), [(False, None), (True, "stop_sign")])
def test_check_dismissed_counts_the_humans_reaction(monkeypatch: pytest.MonkeyPatch,
                                                    agent_key: bool, dismissed: str | None) -> None:
    message = {**AGENT, "reactions": [{"emoji_name": "stop_sign", "user_id": ME}]}
    monkeypatch.setattr(core, "get_client", lambda: FakeClient(message))
    assert core.check_dismissed(2, ME, agent_key) == dismissed


@pytest.mark.parametrize(("profile", "agent_key"), [
    ({}, False), ({"agent_key": None}, False), ({"agent_key": {"name": "Helper"}}, True),
])
def test_session_records_agent_key(monkeypatch: pytest.MonkeyPatch,
                                   profile: dict, agent_key: bool) -> None:
    monkeypatch.setattr(core, "get_profile",
                        lambda: {"result": "success", "user_id": ME, **profile})
    monkeypatch.delenv("TRIGGER_MESSAGE_ID", raising=False)
    monkeypatch.setattr(mcp._session, "my_user_id", None)
    monkeypatch.setattr(mcp._session, "agent_key", False)
    try:
        assert not mcp._init_session("s", "t").startswith("Error")
        assert mcp._session.agent_key is agent_key
        assert [m["id"] for m in (HUMAN, AGENT, PEER) if mcp._is_own(m)] == ([2] if agent_key else [1, 2])
    finally:
        mcp._session.reset()
