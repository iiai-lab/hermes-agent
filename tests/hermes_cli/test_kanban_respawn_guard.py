"""The respawn guard's ``blocker_auth`` evidence (``hermes_cli.kanban_db_respawn_guard``).

A quota/auth ``tasks.last_failure_error`` stamp left by an older run must not park a card a newer
run superseded (#119070; live write-up shimpeiws/hermes-setup#545), and clearing the stamp stays
the operator's retry. Cooldown order, the ``crashed`` exclusion and the curated pattern live in
``test_kanban_db.py``. The ``active_pr`` lift rules live here too: an explicit resumption after
the newest PR comment (an operator ``unblock_task``, or the scheduled park's own deadline wake)
lifts the guard, a crash/reclaim does not, and a newer PR comment re-arms it.
"""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd
from hermes_cli import kanban_db_schedule as kbs


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _seed_ended_run(conn, tid, *, outcome, error=None, ended_at=5_000_000):
    """Claim ``tid`` and close its run with ``outcome``/``error``; the caller
    then resets the task row."""
    kb.claim_task(conn, tid)
    run_id = kb.get_task(conn, tid).current_run_id
    conn.execute(
        "UPDATE task_runs SET outcome=?, status='failed', ended_at=?, error=? WHERE id=?",
        (outcome, ended_at, error, run_id),
    )


def test_respawn_guard_ignores_stale_stamp_after_later_run(kanban_home):
    """A quota/auth ``last_failure_error`` left by an OLDER failure must not
    park the card once a later run ended without that diagnosis.

    The stamp is written only on failures and cleared only on success, an
    unblock, a manual reclaim, ``assign_task`` to another profile or a board transfer, so a run that ends
    ``blocked`` (observation timeout) or ``review_requested`` leaves the stale
    quota string behind.
    Judging the stamp instead of the latest run's own ``error`` parked ready
    cards forever — observed live in shimpeiws/hermes-setup#545 and the same
    wedge as upstream #119070 in the review lane.
    """
    with kbc.connect() as conn:
        stale_stamp = "pid 1 exited rate-limited (quota wall) — requeued"

        # Latest run ended ``blocked`` with no error text: the quota stamp is
        # stale and the card must be allowed to respawn.
        timed_out = kb.create_task(conn, title="timed out", assignee="a")
        _seed_ended_run(conn, timed_out, outcome="blocked")
        conn.execute(
            "UPDATE tasks SET status='ready', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, timed_out),
        )

        # Same stale stamp on the review lane after a ``review_requested``
        # run — the #119070 wedge.
        handed_off = kb.create_task(conn, title="handed off", assignee="a")
        _seed_ended_run(conn, handed_off, outcome="review_requested")
        conn.execute(
            "UPDATE tasks SET status='review', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "last_failure_error=? WHERE id=?",
            (stale_stamp, handed_off),
        )

        conn.commit()

        assert kbd.check_respawn_guard(conn, timed_out) is None
        assert kbd.check_respawn_guard(conn, handed_off, lane="review") is None


def test_respawn_guard_cleared_stamp_lets_operator_retry(kanban_home):
    """``unblock_task`` NULLs ``last_failure_error`` — the operator's "retry".

    A card blocked by a quota/auth ``gave_up`` run must respawn after a real
    unblock even though the run's recorded ``error`` still matches the blocker
    pattern: otherwise the cleared stamp buys nothing and the card re-parks on
    the next tick with no CLI escape left.
    """
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="auth gave up", assignee="a")
        _seed_ended_run(
            conn, tid, outcome="gave_up", error="provider authentication failed",
        )
        conn.execute(
            "UPDATE tasks SET status='blocked', current_run_id=NULL, "
            "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL, "
            "consecutive_failures=2, last_failure_error=? WHERE id=?",
            ("provider authentication failed", tid),
        )
        conn.commit()

        # Guarded while still blocked-fresh: fresh auth evidence, stamp set.
        assert kbd.check_respawn_guard(conn, tid) == "blocker_auth"

        assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) is None


_PR_COMMENT = "Opened https://github.com/example/repo/pull/44 for review."


def _backdate_comments(conn, tid, seconds=60):
    """Second-granularity timestamps: put the PR comment before the resumption
    event that follows it in the same test."""
    with kb.write_txn(conn):
        conn.execute(
            "UPDATE task_comments SET created_at = created_at - ? WHERE task_id = ?",
            (seconds, tid),
        )


def _park_blocked(conn, tid):
    with kb.write_txn(conn):
        conn.execute("UPDATE tasks SET status='blocked' WHERE id=?", (tid,))


def test_active_pr_guard_lifts_for_operator_unblock(kanban_home):
    """An operator ``unblock_task`` after a PR-URL comment lifts ``active_pr``.

    The unblock is an explicit "run it again" — the same intent check 3
    (``recent_success``) already honours — so the card must not sit silently
    held up to 24h: the unblock itself reports success, and from the operator's
    seat the guard would look like it silently undid it.
    """
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="unblocked after PR", assignee="dev")
        kb.add_comment(conn, tid, author="dev", body=_PR_COMMENT)
        _backdate_comments(conn, tid)
        _park_blocked(conn, tid)
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"

        assert kb.unblock_task(conn, tid)
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) is None


def test_active_pr_guard_survives_crash_and_reclaim(kanban_home):
    """A crash or a manual reclaim after the PR comment is no one's decision to
    re-run: ``active_pr`` holds, unlike an unblock or a scheduled wake."""
    with kbc.connect() as conn:
        crash_id = kb.create_task(conn, title="crashed after PR", assignee="dev")
        kb.add_comment(conn, crash_id, author="dev", body=_PR_COMMENT)
        _seed_ended_run(conn, crash_id, outcome="crashed")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET status='ready', current_run_id=NULL, "
                "claim_lock=NULL, claim_expires=NULL, worker_pid=NULL WHERE id=?",
                (crash_id,),
            )
        assert kbd.check_respawn_guard(conn, crash_id) == "active_pr"

        reclaim_id = kb.create_task(conn, title="reclaimed after PR", assignee="dev")
        kb.add_comment(conn, reclaim_id, author="dev", body=_PR_COMMENT)
        assert kb.claim_task(conn, reclaim_id) is not None
        assert kb.reclaim_task(conn, reclaim_id, reason="manual reclaim")
        assert kbd.check_respawn_guard(conn, reclaim_id) == "active_pr"


def test_active_pr_guard_rearms_on_newer_pr_comment_after_unblock(kanban_home):
    """The NEWEST PR comment is the criterion: one posted after the unblock
    re-arms ``active_pr``, and a same-second tie keeps the guard (the
    existing strictly-after rule, fail closed)."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="re-PRed after unblock", assignee="dev")
        kb.add_comment(conn, tid, author="dev", body=_PR_COMMENT)
        _backdate_comments(conn, tid)
        _park_blocked(conn, tid)
        assert kb.unblock_task(conn, tid)

        kb.add_comment(
            conn, tid, author="closer",
            body="Reopened https://github.com/example/repo/pull/45",
        )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"

        # Pull the newest comment down to the unblock event's second: a tie is
        # not strictly after, so the guard stays.
        unblocked_at = conn.execute(
            "SELECT created_at FROM task_events WHERE task_id=? AND kind='unblocked'",
            (tid,),
        ).fetchone()[0]
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_comments SET created_at=? WHERE task_id=? AND rowid=("
                "SELECT MAX(rowid) FROM task_comments WHERE task_id=?)",
                (unblocked_at, tid, tid),
            )
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"


def test_active_pr_guard_lifts_for_scheduled_wake(kanban_home):
    """The worker's own scheduled park waking at its deadline is a deliberate
    resumption (the worker wrote the timer itself), so it lifts ``active_pr``
    like an operator unblock — not a blind restart."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="scheduled wake after PR", assignee="dev")
        kb.add_comment(conn, tid, author="dev", body=_PR_COMMENT)
        _backdate_comments(conn, tid)
        assert kb.schedule_task(conn, tid, until="2000-01-01T00:00:00Z")
        assert kb.get_task(conn, tid).status == "scheduled"
        assert kbd.check_respawn_guard(conn, tid) == "active_pr"

        with kb.write_txn(conn):
            assert kbs.wake_due_scheduled(conn, int(time.time())) == 1
        assert kb.get_task(conn, tid).status == "ready"
        assert kbd.check_respawn_guard(conn, tid) is None
