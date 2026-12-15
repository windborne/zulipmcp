"""The listener wakes on loud or soft mentions, in new messages or edited in, once per message."""
from pathlib import Path
from typing import Any

import pytest

from zulipmcp import listener

ME, OTHER = 7, 8
STARTUP_NEWEST = 100


def _msg(msg_id: int, sender_id: int = OTHER, **extra: Any) -> dict[str, Any]:
    return {"id": msg_id, "type": "stream", "display_recipient": "s", "subject": "t",
            "sender_id": sender_id, "sender_email": "x@example.com", **extra}


class FakeClient:
    def __init__(self, messages: dict[int, dict[str, Any]] | None = None,
                 newest: dict[str, Any] | Exception | None = None) -> None:
        self.messages = messages or {}
        self.newest = newest
        self.reactions: list[int] = []
        self.fetched: list[int] = []

    def get_messages(self, request: dict[str, Any]) -> dict[str, Any]:
        assert request["anchor"] == "newest"
        if isinstance(self.newest, Exception):
            raise self.newest
        return self.newest or {"result": "success", "messages": []}

    def get_raw_message(self, message_id: int) -> dict[str, Any]:
        self.fetched.append(message_id)
        return {"result": "success", "message": self.messages[message_id]}

    def get_subscriptions(self) -> dict[str, Any]:
        return {"result": "success", "subscriptions": [{"name": "s"}]}

    def add_reaction(self, request: dict[str, Any]) -> dict[str, Any]:
        self.reactions.append(request["message_id"])
        return {"result": "success"}


@pytest.fixture
def spawned(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    ids: list[int] = []
    monkeypatch.setattr(listener, "_spawn", lambda cfg, msg: ids.append(msg["id"]))
    return ids


def _waker(client: FakeClient, agent_key: bool = False,
           watermark: int | None = STARTUP_NEWEST,
           wake_on: list[str] | None = None) -> listener._Waker:
    cfg = listener.Config(zuliprc=Path(".zuliprc"), wake_on=wake_on)
    return listener._Waker(cfg, client, ME, agent_key, watermark)


def _new(msg: dict[str, Any], flags: list[str]) -> dict[str, Any]:
    return {"type": "message", "message": msg, "flags": flags}


def _edit(msg_id: int, flags: list[str], content: bool = True) -> dict[str, Any]:
    event: dict[str, Any] = {"type": "update_message", "message_id": msg_id,
                             "message_ids": [msg_id], "flags": flags}
    if content:
        event["rendered_content"] = "<p>hi</p>"
    return event


@pytest.mark.parametrize(("flags", "woke"), [
    (["mentioned"], True),
    (["read", "mentioned"], True),
    (["soft_mentioned"], False),  # a bot needs an explicit mention
    (["read"], False),
    ([], False),
])
def test_new_message_flags(spawned: list[int], flags: list[str], woke: bool) -> None:
    client = FakeClient()
    _waker(client).handle(_new(_msg(101), flags))
    assert spawned == ([101] if woke else [])
    assert client.reactions == spawned


@pytest.mark.parametrize(("agent_key", "msg", "woke"), [
    (False, _msg(101, sender_id=ME), False),  # stock key: every message from my id is mine
    (True, _msg(101, sender_id=ME), True),  # agent key: my human, typing as themselves
    (True, _msg(101, sender_id=ME, actor={"name": "Helper"}), False),  # agent key: me
    (False, _msg(101, type="private"), False),
])
def test_own_and_non_stream_messages(spawned: list[int], agent_key: bool,
                                     msg: dict[str, Any], woke: bool) -> None:
    _waker(FakeClient(), agent_key).handle(_new(msg, ["mentioned", "soft_mentioned"]))
    assert spawned == ([101] if woke else [])


@pytest.mark.parametrize(("agent_key", "wake_on", "flags", "woke"), [
    (True, None, ["mentioned"], False),  # an agent key's loud mentions are its human's
    (True, None, ["soft_mentioned"], True),
    (False, ["mentioned", "soft_mentioned"], ["soft_mentioned"], True),
    (True, ["mentioned", "soft_mentioned"], ["mentioned"], True),
    (False, ["soft_mentioned"], ["mentioned"], False),
    (False, [], ["mentioned", "soft_mentioned"], False),
])
def test_wake_on(spawned: list[int], agent_key: bool, wake_on: list[str] | None,
                 flags: list[str], woke: bool) -> None:
    _waker(FakeClient(), agent_key, wake_on=wake_on).handle(_new(_msg(101), flags))
    assert spawned == ([101] if woke else [])


@pytest.mark.parametrize(("agent_key", "flag"), [(False, "mentioned"), (True, "soft_mentioned")])
def test_edit_adding_a_mention_wakes_once(spawned: list[int], agent_key: bool, flag: str) -> None:
    client = FakeClient({101: _msg(101)})
    waker = _waker(client, agent_key)
    waker.handle(_new(_msg(101), []))
    waker.handle(_edit(101, [flag]))
    waker.handle(_edit(101, [flag]))  # a later edit keeps the flag
    assert spawned == [101]
    assert client.fetched == [101]


def test_edit_of_already_woken_message_is_skipped(spawned: list[int]) -> None:
    client = FakeClient({101: _msg(101)})
    waker = _waker(client)
    waker.handle(_new(_msg(101), ["mentioned"]))
    waker.handle(_edit(101, ["mentioned"]))
    assert spawned == [101]
    assert client.fetched == []


@pytest.mark.parametrize(("event", "msg_id"), [
    (_edit(STARTUP_NEWEST, ["mentioned"]), STARTUP_NEWEST),  # pre-startup
    (_edit(101, ["mentioned"], content=False), 101),  # topic move only
    (_edit(101, ["read"]), 101),  # no mention
])
def test_edits_that_do_not_wake(spawned: list[int], event: dict[str, Any], msg_id: int) -> None:
    client = FakeClient({msg_id: _msg(msg_id)})
    _waker(client).handle(event)
    assert spawned == [] and client.fetched == []


@pytest.mark.parametrize(("agent_key", "msg", "woke"), [
    (False, _msg(101, sender_id=ME), False),
    (True, _msg(101, sender_id=ME), True),
    (True, _msg(101, sender_id=ME, actor={"name": "Helper"}), False),
    (False, _msg(101, type="private"), False),
])
def test_edit_own_and_non_stream(spawned: list[int], agent_key: bool,
                                 msg: dict[str, Any], woke: bool) -> None:
    _waker(FakeClient({101: msg}), agent_key).handle(_edit(101, ["mentioned", "soft_mentioned"]))
    assert spawned == ([101] if woke else [])


def test_failed_request_skips_the_event(spawned: list[int]) -> None:
    class TimingOut(FakeClient):
        def get_raw_message(self, message_id: int) -> dict[str, Any]:
            raise TimeoutError("timed out")

    waker = _waker(TimingOut({101: _msg(101), 102: _msg(102)}))
    waker.handle(_edit(101, ["mentioned"]))  # must not raise out of the callback
    waker.handle(_new(_msg(102), ["mentioned"]))
    assert spawned == [102]


def test_failed_wake_can_retry_on_a_later_edit(spawned: list[int]) -> None:
    class Flaky(FakeClient):
        fail = True

        def get_subscriptions(self) -> dict[str, Any]:
            if self.fail:
                raise TimeoutError("timed out")
            return super().get_subscriptions()

    client = Flaky({101: _msg(101)})
    waker = _waker(client)
    waker.handle(_new(_msg(101), ["mentioned"]))
    client.fail = False
    waker.handle(_edit(101, ["mentioned"]))
    assert spawned == [101]


def test_edit_in_a_live_topic_waits_for_the_session_to_end(
        spawned: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    alive = {"s": True}
    monkeypatch.setattr(listener, "_session_alive", lambda stream, topic: alive["s"])
    client = FakeClient({101: _msg(101)})
    waker = _waker(client)
    waker.handle(_edit(101, ["mentioned"]))  # the running session never sees edits
    assert spawned == [] and client.reactions == []
    alive["s"] = False
    waker.handle(_edit(101, ["mentioned"]))
    assert spawned == [101]


def test_unknown_watermark_waits_for_first_message_event(spawned: list[int]) -> None:
    client = FakeClient({50: _msg(50), 120: _msg(120), 130: _msg(130)})
    waker = _waker(client, watermark=None)
    waker.handle(_edit(50, ["mentioned"]))  # nothing observed yet: could be old
    waker.handle(_new(_msg(120), []))
    waker.handle(_edit(50, ["mentioned"]))  # older than the first event seen
    waker.handle(_edit(120, ["mentioned"]))
    waker.handle(_edit(130, ["mentioned"]))
    assert spawned == [120, 130]


def test_woken_ids_are_bounded(spawned: list[int], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(listener, "WOKEN_MAX", 2)
    waker = _waker(FakeClient())
    for msg_id in (101, 102, 103):
        waker.handle(_new(_msg(msg_id), ["mentioned"]))
    assert list(waker._woken) == [102, 103]


@pytest.mark.parametrize(("newest", "expected"), [
    ({"result": "success", "messages": [{"id": 42}]}, 42),
    ({"result": "success", "messages": []}, 0),
    ({"result": "error", "msg": "nope"}, None),
    (ConnectionError("down"), None),
])
def test_newest_message_id(newest: dict[str, Any] | Exception, expected: int | None) -> None:
    assert listener._newest_message_id(FakeClient(newest=newest)) == expected


@pytest.mark.parametrize(("value", "flags"), [
    ("mentioned, soft_mentioned", ["mentioned", "soft_mentioned"]),
    ("soft_mentioned", ["soft_mentioned"]),
    ("", []),
])
def test_wake_on_parsing(value: str, flags: list[str]) -> None:
    assert listener._flag_list(value) == flags
