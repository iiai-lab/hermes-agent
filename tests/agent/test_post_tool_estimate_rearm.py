"""The estimate-path re-arm guard: post-tool compressions that committed on the whole-request
ROUGH estimate (usage-less route) do not immediately re-fire on the same inflated figure.

Real incident (2026-12-06): a usage-less route with a 1M-context model crossed the fixed 110k
threshold on the rough estimate alone (system prompt + tool schemas + a protected tail the
compression cannot shrink); after each committed compression the next tool round re-crossed
within seconds — 19 committed post-tool compressions in 60 minutes, ~22s apart, on one worker
chain. Anchored/real-usage pressure bypasses the guard, and the guard lapses, so genuinely
growing context still compacts (the estimate must remain usable on usage-less routes, #2153).
"""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from agent import turn_preflight
from agent.turn_preflight import (
    _ESTIMATE_REARM_COOLDOWN_SEC,
    _ESTIMATE_REARM_GROWTH_RATIO,
    compress_after_tool_results,
)


class _Stop(Exception):
    """Raised by the recording double once the caller has invoked ``_compress_context``."""


def _messages(size: int = 8_000) -> list:
    return [
        {"role": "user", "content": "x" * size},
        {"role": "assistant", "content": "y" * size},
        {"role": "user", "content": "current ask"},
    ]


def _agent(messages_out=None, calls=None, **compressor_overrides) -> SimpleNamespace:
    def _compress(messages, _system, **kwargs):
        if calls is not None:
            calls.append(kwargs.get("trigger"))
        if messages_out is None:
            raise _Stop
        return messages_out, "sys"

    compressor_kwargs = dict(
        threshold_tokens=1_000,
        context_length=200_000,
        summary_target_ratio=0.2,
        protect_first_n=1,
        protect_last_n=1,
        last_prompt_tokens=0,
        last_compression_rough_tokens=0,
        awaiting_real_usage_after_compression=False,
        should_compress=lambda _tokens: True,
    )
    compressor_kwargs.update(compressor_overrides)
    compressor = SimpleNamespace(**compressor_kwargs)
    return SimpleNamespace(
        context_compressor=compressor,
        compression_enabled=True,
        model="m",
        session_id="s1",
        max_compression_attempts=3,
        _compression_feasibility_checked=True,
        _emit_status=lambda _msg: None,
        _safe_print=lambda *_a: None,
        _compress_context=_compress,
        tools=[],
        _usage_anchor=None,
        _compression_skipped_due_to_lock=None,
    )


def _drive(agent: SimpleNamespace, messages: list) -> None:
    compress_after_tool_results(
        agent,
        messages=messages,
        system_message="sys",
        user_message="current ask",
        active_system_prompt="sys",
        conversation_history=None,
        compression_attempts=0,
        max_compression_attempts=3,
        effective_task_id="task",
        final_response=None,
        turn_exit_reason=None,
        current_turn_user_idx=len(messages) - 1,
    )


def test_estimate_commit_arms_rearm_guard(monkeypatch):
    calls: list = []
    compressed = _messages(size=100)
    agent = _agent(messages_out=compressed, calls=calls)

    def _stop_after_arm(_agent, _messages, _history):
        raise _Stop

    monkeypatch.setattr(
        turn_preflight, "conversation_history_after_compression", _stop_after_arm
    )
    with pytest.raises(_Stop):
        _drive(agent, _messages())

    armed = getattr(agent.context_compressor, "_estimate_rearm_after_commit", None)
    assert isinstance(armed, tuple) and len(armed) == 2
    until, floor = armed
    remaining = until - time.monotonic()
    assert 0 < remaining <= _ESTIMATE_REARM_COOLDOWN_SEC
    # Floor sits above the post-compression estimate by the growth ratio.
    assert floor > 0
    assert calls == ["post_tool"]


def test_rearm_guard_blocks_immediate_refire():
    calls: list = []
    agent = _agent(messages_out=None, calls=calls)
    # Armed moments ago with a floor far above the current estimate.
    agent.context_compressor._estimate_rearm_after_commit = (
        time.monotonic() + _ESTIMATE_REARM_COOLDOWN_SEC,
        10_000_000,
    )
    _drive(agent, _messages())  # must return without reaching _compress_context
    assert calls == []


def test_rearm_guard_releases_when_estimate_grows_past_floor():
    calls: list = []
    agent = _agent(messages_out=None, calls=calls)
    # The transcript grew well past the post-commit floor: compression must fire again.
    agent.context_compressor._estimate_rearm_after_commit = (
        time.monotonic() + _ESTIMATE_REARM_COOLDOWN_SEC,
        10,
    )
    with pytest.raises(_Stop):
        _drive(agent, _messages())
    assert calls == ["post_tool"]


def test_rearm_guard_lapses_after_cooldown():
    calls: list = []
    agent = _agent(messages_out=None, calls=calls)
    # Guard expired: even a huge floor must not block any more.
    agent.context_compressor._estimate_rearm_after_commit = (
        time.monotonic() - 1.0,
        10_000_000,
    )
    with pytest.raises(_Stop):
        _drive(agent, _messages())
    assert calls == ["post_tool"]


def test_real_usage_pressure_bypasses_guard():
    calls: list = []
    agent = _agent(messages_out=None, calls=calls, last_prompt_tokens=5_000)
    agent.context_compressor._estimate_rearm_after_commit = (
        time.monotonic() + _ESTIMATE_REARM_COOLDOWN_SEC,
        10_000_000,
    )
    # Real provider usage decides; the estimate-path guard must never apply to it.
    with pytest.raises(_Stop):
        _drive(agent, _messages())
    assert calls == ["post_tool"]


def test_floor_is_anchored_on_threshold_when_post_commit_estimate_is_below_it(
    monkeypatch,
):
    """A post-commit rough estimate under the trigger must not yield a floor at/below the trigger
    (it would defer nothing); the floor must clear the threshold by the ratio."""
    agent = _agent(messages_out=_messages(size=100), threshold_tokens=50_000)

    def _stop_after_arm(_agent, _messages, _history):
        raise _Stop

    monkeypatch.setattr(
        turn_preflight, "conversation_history_after_compression", _stop_after_arm
    )
    with pytest.raises(_Stop):
        _drive(agent, _messages())

    _until, floor = agent.context_compressor._estimate_rearm_after_commit
    assert floor == pytest.approx(50_000 * _ESTIMATE_REARM_GROWTH_RATIO)


def test_floor_follows_post_commit_estimate_when_it_exceeds_threshold(monkeypatch):
    """Post-commit rough already above the trigger -> floor scales from that estimate."""
    agent = _agent(messages_out=_messages(size=40_000), threshold_tokens=100)

    def _stop_after_arm(_agent, _messages, _history):
        raise _Stop

    monkeypatch.setattr(
        turn_preflight, "conversation_history_after_compression", _stop_after_arm
    )
    with pytest.raises(_Stop):
        _drive(agent, _messages())

    _until, floor = agent.context_compressor._estimate_rearm_after_commit
    assert floor > 100 * _ESTIMATE_REARM_GROWTH_RATIO


def test_noop_compression_returning_same_list_does_not_arm_guard():
    """A failed/aborted/gated pass hands the input list back; that is not a commit."""
    calls: list = []
    messages = _messages()
    agent = _agent(messages_out=messages, calls=calls)  # lock flag stays falsy
    _drive(agent, messages)
    assert calls == ["post_tool"]
    assert (
        getattr(agent.context_compressor, "_estimate_rearm_after_commit", None) is None
    )


def _real_compressor():
    from unittest.mock import patch

    from agent.context_compressor import ContextCompressor

    with patch(
        "agent.context_compressor.get_model_context_length", return_value=100_000
    ):
        return ContextCompressor(
            model="test/model",
            threshold_percent=0.85,
            protect_first_n=2,
            protect_last_n=2,
            quiet_mode=True,
        )


def _arm(cc) -> tuple:
    armed = (time.monotonic() + _ESTIMATE_REARM_COOLDOWN_SEC, 1_000_000.0)
    cc._estimate_rearm_after_commit = armed
    return armed


def test_real_compressor_starts_disarmed():
    assert getattr(_real_compressor(), "_estimate_rearm_after_commit", None) is None


def test_session_boundary_disarms_guard():
    """/new, /reset and session end must not inherit a cooldown's worth of deferral."""
    cc = _real_compressor()
    _arm(cc)
    cc._reset_session_compaction_state()
    assert cc._estimate_rearm_after_commit is None


def test_bind_session_state_disarms_guard():
    cc = _real_compressor()
    _arm(cc)
    cc.bind_session_state(None, "another-session")
    assert cc._estimate_rearm_after_commit is None


def test_model_switch_disarms_guard():
    """The floor was measured against the previous runtime's rough estimate."""
    cc = _real_compressor()
    _arm(cc)
    cc.update_model("other/model", 100_000)
    assert cc._estimate_rearm_after_commit is None


def test_lock_skip_noop_does_not_arm_guard():
    calls: list = []
    messages = _messages()
    agent = _agent(messages_out=messages, calls=calls)
    agent._compression_skipped_due_to_lock = True
    _drive(agent, messages)  # lock-skip refund path; returns normally
    assert calls == ["post_tool"]
    assert (
        getattr(agent.context_compressor, "_estimate_rearm_after_commit", None) is None
    )
