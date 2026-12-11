"""The respawn guard waits until a provider-stated reset (Z.AI 1308 et al.), not a flat 300 s."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from agent.error_classifier import FailoverReason, classify_api_error
from agent.retry_utils import cn_reset_epoch, reset_delay_from_message, reset_epoch_from_message
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd

CN_1308 = "[1308][已达到 5 小时的使用上限。您的限额将在 2026-12-11 18:07:23 重置。][2026121117214]"
CLAUDE_CODE_1308 = (
    "API Error: Server is temporarily limiting requests (not your usage limit) · " + CN_1308
)
# 18:07:23 at UTC+8 is 10:07:23 UTC.
RESET_EPOCH = datetime(2026, 12, 11, 10, 7, 23, tzinfo=timezone.utc).timestamp()


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


# --- parsing ------------------------------------------------------------------------------


def test_cn_reset_is_read_as_utc_plus_8():
    assert cn_reset_epoch(CN_1308) == RESET_EPOCH
    assert cn_reset_epoch("您的限额将于 2026-12-11 18:07 恢复") == RESET_EPOCH - 23
    assert cn_reset_epoch("重置于 2026-12-11 18:07:23") == RESET_EPOCH
    assert cn_reset_epoch("no reset here") is None
    assert cn_reset_epoch("将在 2026-13-45 18:07:23 重置") is None  # not a date


def test_reset_epoch_absolute_instant_is_that_instant(monkeypatch):
    import agent.retry_utils as ru

    monkeypatch.setattr(ru.time, "time", lambda: RESET_EPOCH - 3600)
    assert reset_epoch_from_message(CLAUDE_CODE_1308, seen_at=0) == pytest.approx(RESET_EPOCH)
    assert reset_delay_from_message(CLAUDE_CODE_1308) == pytest.approx(3600)


def test_reset_epoch_duration_is_anchored_at_seen_at():
    # A duration counts from when the error was recorded, never from "now".
    assert reset_epoch_from_message("usage limit, resets in 2 hours", seen_at=1000.0) == 1000.0 + 7200
    assert reset_epoch_from_message("Rate limit reached for requests", seen_at=1000.0) is None


@pytest.mark.parametrize("status", [429, None])
@pytest.mark.parametrize("message", [CN_1308, CLAUDE_CODE_1308])
def test_zai_1308_is_a_rate_limit_not_billing(status, message):
    class _Err(Exception):
        def __init__(self):
            super().__init__(message)
            self.status_code = status
            self.message = message
            self.body = None

    assert classify_api_error(_Err(), provider="zai", model="glm-5.3-flash").reason == FailoverReason.rate_limit


# --- the guard ----------------------------------------------------------------------------


def _seed_rate_limited_run(conn, *, ended_at: int, last_output: str) -> str:
    tid = kb.create_task(conn, title="rl-reset", assignee="a")
    kb.claim_task(conn, tid)
    run_id = kb.get_task(conn, tid).current_run_id
    conn.execute(
        "UPDATE task_runs SET outcome='rate_limited', status='rate_limited', ended_at=?, "
        "error=? WHERE id=?",
        (ended_at, "pid 1 exited rate-limited (quota wall) — requeued without counting a failure", run_id),
    )
    conn.execute(
        "INSERT INTO task_events (task_id, run_id, kind, payload, created_at) VALUES (?, ?, ?, ?, ?)",
        (tid, run_id, "worker_result",
         json.dumps({"pid": 1, "exit_code": 75, "last_output": last_output}), ended_at),
    )
    conn.execute(
        "UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, claim_expires=NULL, "
        "worker_pid=NULL, last_failure_error=? WHERE id=?",
        ("pid 1 exited rate-limited (quota wall) — requeued", tid),
    )
    conn.commit()
    return tid


def test_guard_waits_until_the_stated_reset(kanban_home, monkeypatch):
    import hermes_cli.kanban_db as _kb

    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    ended = int(RESET_EPOCH) - 2 * 3600  # hit the wall two hours before the reset
    with kbc.connect() as conn:
        tid = _seed_rate_limited_run(conn, ended_at=ended, last_output=CLAUDE_CODE_1308)

        # Well past the flat 300 s, still before the reset: keep waiting.
        monkeypatch.setattr(_kb.time, "time", lambda: ended + 400)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(_kb.time, "time", lambda: RESET_EPOCH - 1)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"

        # At the reset: allowed, and not trapped by blocker_auth.
        monkeypatch.setattr(_kb.time, "time", lambda: RESET_EPOCH + 1)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_guard_releases_once_the_stated_reset_has_passed_with_a_running_clock(kanban_home, monkeypatch):
    """A real clock moves between the guard's own read and the reset parser's: a passed instant
    must not become a deadline that trails "now" until the 8-day cap."""
    import hermes_cli.kanban_db as _kb

    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    ended = int(RESET_EPOCH) - 2 * 3600
    with kbc.connect() as conn:
        tid = _seed_rate_limited_run(conn, ended_at=ended, last_output=CLAUDE_CODE_1308)
        ticks = iter(RESET_EPOCH + 3600 + 0.25 * i for i in range(1000))
        monkeypatch.setattr(_kb.time, "time", lambda: next(ticks))
        assert kbd.check_respawn_guard(conn, tid) is None


def test_guard_without_a_readable_reset_keeps_the_flat_cooldown(kanban_home, monkeypatch):
    import hermes_cli.kanban_db as _kb

    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    now = 5_000_000
    with kbc.connect() as conn:
        tid = _seed_rate_limited_run(
            conn, ended_at=now,
            last_output="Z.AI / GLM rate-limited every one of 3 attempts.\n\n"
                        "Provider said: HTTP 429: Rate limit reached for requests",
        )
        monkeypatch.setattr(_kb.time, "time", lambda: now + 100)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(_kb.time, "time", lambda: now + 400)
        assert kbd.check_respawn_guard(conn, tid) is None


def test_guard_caps_a_far_reset_at_eight_days(kanban_home, monkeypatch):
    import hermes_cli.kanban_db as _kb

    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
    far = datetime(2027, 6, 1, 0, 0, 0, tzinfo=timezone(timedelta(hours=8)))
    ended = int(RESET_EPOCH)
    with kbc.connect() as conn:
        tid = _seed_rate_limited_run(
            conn, ended_at=ended, last_output=f"您的限额将在 {far:%Y-%m-%d %H:%M:%S} 重置",
        )
        monkeypatch.setattr(_kb.time, "time", lambda: ended + 8 * 86400 - 10)
        assert kbd.check_respawn_guard(conn, tid) == "rate_limit_cooldown"
        monkeypatch.setattr(_kb.time, "time", lambda: ended + 8 * 86400 + 10)
        assert kbd.check_respawn_guard(conn, tid) is None
