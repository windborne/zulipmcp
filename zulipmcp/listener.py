"""Listen for Zulip @mentions and spawn one agent session per (stream, topic).

Defaults:
- `./.zuliprc` from the current working directory
- `./.mcp.json` from the current working directory (if present)
- bundled `default_system_prompt.md` (resolved relative to this file)
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import zulip

from .agent_backends import build_agent_cmd, build_agent_env
from . import core as zulip_core

PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_SYSTEM_PROMPT_PATH = PACKAGE_DIR / "default_system_prompt.md"

PRIVATE_STREAM_NOT_INVITED = (
    "I don't have access to this private stream. "
    "To use me here, a stream admin needs to invite me first. "
    "You can do this from the stream settings \u2192 Subscribers \u2192 add the bot."
)


@dataclass
class Config:
    """CLI args map 1:1 to fields."""
    zuliprc: Path
    backend: str = "claude"
    agent_command: str | None = None
    mcp_config: Path = Path(".mcp.json")
    system_prompt: Path = DEFAULT_SYSTEM_PROMPT_PATH
    working_dir: Path = Path(".")
    log_dir: Path = Path("./logs")
    codex_permission_mode: str = "parity"
    opencode_model: str = ""
    opencode_agent: str = ""
    backend_flags: list[str] = field(default_factory=list)
    wake_on: list[str] | None = None

    def __post_init__(self):
        if self.backend not in {"claude", "codex", "opencode"}:
            raise ValueError(f"Unsupported backend: {self.backend!r}")
        if self.agent_command is None:
            self.agent_command = self.backend
        self.zuliprc = Path(self.zuliprc)
        self.mcp_config = Path(self.mcp_config)
        self.system_prompt = Path(self.system_prompt)
        self.working_dir = Path(self.working_dir)
        self.log_dir = Path(self.log_dir)


# One session per (stream, topic). Value is the Popen object.
_sessions: dict[tuple[str, str], subprocess.Popen] = {}
_lock = threading.Lock()


def _slug(text: str) -> str:
    """Sanitize user-controlled names for filenames."""
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("._") or "untitled"
    return slug[:100]


def _session_alive(stream: str, topic: str) -> bool:
    """True if a spawned session for this (stream, topic) is still running."""
    with _lock:
        p = _sessions.get((stream.lower(), topic.lower()))
        return p is not None and p.poll() is None


def _spawn(cfg: Config, msg: dict[str, Any]) -> None:
    """Launch an agent session for this message, if not already running."""
    stream, topic = msg["display_recipient"], msg["subject"]
    key = (stream.lower(), topic.lower())

    if _session_alive(stream, topic):
        return

    cfg.log_dir.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y%m%d_%H%M%S")
    log_path = cfg.log_dir / f"{ts}_{_slug(key[0])}_{_slug(key[1])}.jsonl"
    fh = open(log_path, "w")
    try:
        env = build_agent_env(cfg, msg)
        cmd = build_agent_cmd(cfg, stream, topic, env)
        proc = subprocess.Popen(
            cmd,
            cwd=cfg.working_dir, env=env,
            stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
        )
    except Exception as exc:
        print(
            json.dumps(
                {"type": "launcher.error", "backend": cfg.backend, "error": str(exc)}
            ),
            file=fh,
        )
        fh.close()
        print(
            f"[listener] Failed to spawn {cfg.backend} session for #{stream} > {topic}: "
            f"{exc} (see {log_path})",
            file=sys.stderr,
        )
        return
    with _lock:
        _sessions[key] = proc

    def reap():
        proc.wait()
        fh.close()
        with _lock:
            _sessions.pop(key, None)

    threading.Thread(target=reap, daemon=True, name=f"reap:{key[0]}/{key[1]}").start()
    print(
        f"[listener] Spawned {cfg.backend} session for #{stream} > {topic} (pid={proc.pid})",
        file=sys.stderr,
    )


# Message flags that wake the listener when --wake-on isn't given. A bot
# wakes when someone mentions it explicitly. An agent key posts as its
# human, whose ordinary mentions are for the human, so it wakes on soft
# mentions: `soft_mentioned` is a flag some servers set for mentions that
# don't notify (stock servers never send it).
DEFAULT_WAKE_FLAGS = frozenset({"mentioned"})
AGENT_KEY_WAKE_FLAGS = frozenset({"soft_mentioned"})
WOKEN_MAX = 10_000


def _newest_message_id(client: Any) -> int | None:
    """Newest message id visible at startup, or None if it can't be fetched."""
    try:
        res = client.get_messages({
            "anchor": "newest", "num_before": 1, "num_after": 0, "apply_markdown": False,
        })
    except Exception:
        return None
    if res.get("result") != "success":
        return None
    return max((m["id"] for m in res.get("messages", [])), default=0)


class _Waker:
    """Turn mention events into agent sessions: one wake path for new and edited messages."""

    def __init__(self, cfg: Config, client: Any, me: int, agent_key: bool,
                 watermark: int | None) -> None:
        self.cfg = cfg
        self.client = client
        self.me = me
        self.agent_key = agent_key
        if cfg.wake_on is not None:
            self.wake_flags = frozenset(cfg.wake_on)
        else:
            self.wake_flags = AGENT_KEY_WAKE_FLAGS if agent_key else DEFAULT_WAKE_FLAGS
        # Edits to ids at or below the watermark never wake, since an earlier
        # process may have woken for them. None until known: the first
        # message event sets it, and no edit wakes before then.
        self.watermark = watermark
        self._woken: dict[int, None] = {}  # insertion-ordered, bounded set

    def handle(self, event: dict[str, Any]) -> None:
        """Event callback. A failed request skips this event; raising would stop the listener."""
        try:
            self._dispatch(event)
        except Exception as e:
            print(f"[listener] Skipped {event.get('type')} event: {e!r}", file=sys.stderr)

    def _dispatch(self, event: dict[str, Any]) -> None:
        if event.get("type") == "message":
            msg = event["message"]
            if self.watermark is None:
                self.watermark = msg["id"] - 1
            if not self.wake_flags.isdisjoint(event.get("flags", [])):
                self.wake(msg)
        elif event.get("type") == "update_message":
            self._on_edit(event)

    def _on_edit(self, event: dict[str, Any]) -> None:
        """Wake for a content edit that left a mention, unless already handled."""
        msg_id = event.get("message_id")
        if ("rendered_content" not in event  # topic/stream move, not a content edit
                or self.wake_flags.isdisjoint(event.get("flags", []))
                or not isinstance(msg_id, int) or msg_id in self._woken
                or self.watermark is None or msg_id <= self.watermark):
            return
        res = self.client.get_raw_message(msg_id)
        if res.get("result") != "success":
            return
        msg = res["message"]
        # A running session hears only new messages, so it would never see
        # this edit. Leave it unrecorded so an edit after the session ends
        # still wakes, and skip the :eyes: since nothing will answer.
        if msg.get("type") == "stream" and _session_alive(msg["display_recipient"], msg["subject"]):
            return
        self.wake(msg)

    def wake(self, msg: dict[str, Any]) -> None:
        """Subscribe if needed, ack with :eyes:, and spawn a session for ``msg``."""
        if (msg.get("type") != "stream" or msg["id"] in self._woken
                or zulip_core.is_own_message(msg, self.me, self.agent_key)):
            return
        stream = msg["display_recipient"]
        topic = msg["subject"]

        # Ids are recorded only after the lookups, so a request that fails
        # here leaves the message free to wake on a later edit.
        if not self._is_subscribed(stream):
            if self._is_stream_private(stream):
                self._record(msg["id"])
                # Private stream the bot wasn't invited to — send error
                if zulip_core.is_stream_write_allowed(stream):
                    try:
                        self.client.send_message({
                            "type": "stream",
                            "to": stream,
                            "topic": topic,
                            "content": PRIVATE_STREAM_NOT_INVITED,
                        })
                    except Exception as e:
                        print(f"[listener] Failed to send private-stream error to #{stream} > {topic}: {e}",
                              file=sys.stderr)
                return

            # Public stream — auto-subscribe so the session can read/listen
            if self._ensure_subscribed(stream):
                print(f"[listener] Auto-subscribed to public stream #{stream}", file=sys.stderr)
            else:
                print(f"[listener] Failed to auto-subscribe to #{stream}", file=sys.stderr)

        self._record(msg["id"])
        try:
            self.client.add_reaction({"message_id": msg["id"], "emoji_name": "eyes"})
        except Exception:
            pass
        _spawn(self.cfg, msg)

    def _record(self, msg_id: int) -> None:
        self._woken[msg_id] = None
        if len(self._woken) > WOKEN_MAX:
            del self._woken[next(iter(self._woken))]

    def _is_subscribed(self, stream_name: str) -> bool:
        """Check if the bot is subscribed to a stream."""
        result = self.client.get_subscriptions()
        if result.get("result") != "success":
            return False
        return any(
            sub["name"].lower() == stream_name.lower()
            for sub in result.get("subscriptions", [])
        )

    def _is_stream_private(self, stream_name: str) -> bool:
        """Check if a stream is private (invite_only) via the Zulip API."""
        result = self.client.get_streams(include_public=True, include_subscribed=True)
        if result.get("result") != "success":
            return True  # can't determine — assume private (safer)
        for s in result.get("streams", []):
            if s["name"].lower() == stream_name.lower():
                return s.get("invite_only", False)
        return True  # stream not in results — must be private (all public streams are always returned)

    def _ensure_subscribed(self, stream_name: str) -> bool:
        """Subscribe the bot to a public stream. Returns True on success."""
        result = self.client.add_subscriptions(streams=[{"name": stream_name}])
        return result.get("result") == "success"


def run(cfg: Config):
    """Block forever, dispatching mentions (new or edited in) to _spawn()."""
    if not cfg.zuliprc.exists():
        raise FileNotFoundError(
            f"Zulip config not found: {cfg.zuliprc} "
            "(set --zuliprc or place .zuliprc in the current working directory)"
        )
    if cfg.backend_flags:
        saved = cfg.backend_flags
        try:
            cfg.backend_flags = []
            base_env = build_agent_env(cfg, {"id": 0, "sender_email": ""})
            base_cmd = build_agent_cmd(cfg, "_", "_", base_env)
            for flag in saved:
                if flag.startswith("--") and flag in base_cmd:
                    print(f"[listener] WARNING: passthrough flag '{flag}' conflicts with a "
                          f"hardcoded flag and may cause unexpected behavior", file=sys.stderr)
        except Exception as exc:
            print(
                f"[listener] WARNING: could not check passthrough flag conflicts: {exc}",
                file=sys.stderr,
            )
        finally:
            cfg.backend_flags = saved
    client = zulip.Client(config_file=str(cfg.zuliprc))
    profile = client.get_profile()
    me = profile["user_id"]
    # Servers with agent keys return agent_key on /users/me only for one.
    agent_key = profile.get("agent_key") is not None
    waker = _Waker(cfg, client, me, agent_key, _newest_message_id(client))
    print(
        f"[listener] Listening as user_id={me}, backend={cfg.backend}, "
        f"wake_on={','.join(sorted(waker.wake_flags))}, log_dir={cfg.log_dir}",
        file=sys.stderr,
    )
    client.call_on_each_event(waker.handle, event_types=["message", "update_message"])


def _flag_list(value: str) -> list[str]:
    return [f.strip() for f in value.split(",") if f.strip()]


def main():
    p = argparse.ArgumentParser(
        description="Zulip agent listener",
        epilog="See zulipmcp README for full setup instructions.",
    )
    p.add_argument("--zuliprc", default=".zuliprc",
                   help="Path to .zuliprc (default: ./.zuliprc)")
    p.add_argument("--backend", choices=["claude", "codex", "opencode"], default="claude",
                   help="Agent backend to spawn (default: claude)")
    p.add_argument("--agent-command", default=None,
                   help="Agent CLI binary name/path (default: backend name)")
    p.add_argument("--mcp-config", default=".mcp.json",
                   help="Path to .mcp.json for agent sessions (default: ./.mcp.json if present)")
    p.add_argument(
        "--system-prompt",
        default=str(DEFAULT_SYSTEM_PROMPT_PATH),
        help=(
            "Path to system prompt file "
            f"(default: {DEFAULT_SYSTEM_PROMPT_PATH.name} bundled with zulipmcp)"
        ),
    )
    p.add_argument("--working-dir", default=".", help="Working directory for sessions")
    p.add_argument("--log-dir", default="./logs", help="Session log directory")
    p.add_argument(
        "--codex-permission-mode",
        choices=["parity", "workspace-write", "read-only", "none"],
        default="parity",
        help=(
            "Codex permission preset: parity uses --yolo for full bypass like the Claude default; "
            "workspace-write/read-only use noninteractive sandboxed modes; none adds no flags "
            "(default: parity)"
        ),
    )
    p.add_argument(
        "--opencode-model", default="",
        help="OpenCode model in provider/model format (e.g. 'anthropic/claude-sonnet-4-5')",
    )
    p.add_argument(
        "--opencode-agent", default="",
        help="OpenCode agent name (passed as --agent)",
    )
    p.add_argument(
        "--wake-on", type=_flag_list, default=None,
        metavar="FLAG[,FLAG...]",
        help=(
            "Message flags that start a session (default: mentioned; "
            "soft_mentioned under an agent key)"
        ),
    )
    p.add_argument(
        "backend_flags", nargs=argparse.REMAINDER,
        help="Additional flags forwarded to the selected backend (place after --)",
    )
    a = p.parse_args()
    flags = a.backend_flags or []
    if flags and flags[0] == "--":
        flags = flags[1:]
    a.backend_flags = flags
    run(Config(**vars(a)))


if __name__ == "__main__":
    main()
