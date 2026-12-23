"""Tests for the gateway loop-level transient-network-error safety net.

Issues #31066 / #31110: unhandled ``telegram.error.TimedOut`` (or peer
``NetworkError`` / ``httpx`` connection error) propagating to the
asyncio event loop killed the gateway process, taking down every
profile attached to the same runner. The safety net installed in
:func:`gateway.run.start_gateway` catches the transient crash class
and logs+swallows it; non-transient errors still surface.

These tests pin the classifier and the loop handler so the safety net
can't silently regress to swallowing every exception.
"""

from __future__ import annotations

import asyncio
import logging

import pytest

from gateway.run import (
    _gateway_loop_exception_handler,
    _is_transient_network_error,
)

# ----- Fake exception classes that mimic the real wire types ----------
# We avoid importing telegram / httpx here so the test runs in environments
# without those packages installed (the classifier matches on class name).

class TimedOut(Exception):
    """Stand-in for ``telegram.error.TimedOut``."""

class NetworkError(Exception):
    """Stand-in for ``telegram.error.NetworkError``."""

class ConnectError(Exception):
    """Stand-in for ``httpx.ConnectError``."""

class ReadTimeout(Exception):
    """Stand-in for ``httpx.ReadTimeout``."""

class PoolTimeout(Exception):
    """Stand-in for ``httpx.PoolTimeout``."""

class ClientConnectorError(Exception):
    """Stand-in for ``aiohttp.ClientConnectorError``."""

class SomeUnrelatedBug(Exception):
    """A non-transient error that should NOT be swallowed."""

# ---------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------

@pytest.mark.parametrize(
    "exc_cls",
    [
        TimedOut,
        NetworkError,
        ConnectError,
        ReadTimeout,
        PoolTimeout,
        ClientConnectorError,
    ],
)
def test_transient_classifier_matches_known_network_errors(exc_cls):
    """Every well-known transient network exception class is classified."""
    assert _is_transient_network_error(exc_cls("boom")) is True

# ---------------------------------------------------------------------
# Loop handler
# ---------------------------------------------------------------------

def test_handler_delegates_unknown_errors_to_default(monkeypatch):
    """A non-transient error is forwarded to ``loop.default_exception_handler``."""
    loop = asyncio.new_event_loop()
    try:
        forwarded: list[dict] = []

        def fake_default(ctx):
            forwarded.append(ctx)

        monkeypatch.setattr(loop, "default_exception_handler", fake_default)

        context = {
            "message": "Something else broke",
            "exception": SomeUnrelatedBug("real bug"),
        }
        _gateway_loop_exception_handler(loop, context)
        assert forwarded == [context]
    finally:
        loop.close()


def test_handler_keeps_swallowing_transient_errors_with_a_warning(monkeypatch, caplog):
    """The peer-hangup branch must not change how transient network errors are handled."""
    loop = asyncio.new_event_loop()
    try:
        forwarded: list[dict] = []
        monkeypatch.setattr(loop, "default_exception_handler", forwarded.append)

        with caplog.at_level(logging.WARNING):
            _gateway_loop_exception_handler(loop, {"exception": TimedOut("poll")})

        assert forwarded == []
        assert any("transient network error" in r.getMessage() for r in caplog.records)
    finally:
        loop.close()


# ---------------------------------------------------------------------
# Peer hangup during transport teardown (WinError 10054 flood)
# ---------------------------------------------------------------------

class _Callback:
    """Stands in for the asyncio ``Handle`` whose repr names the failing callback."""

    def __init__(self, name: str):
        self._name = name

    def __repr__(self) -> str:
        return f"<Handle {self._name}(<_ProactorSocketTransport fd=1>)>"


def _context(exc: BaseException, callback_name: str) -> dict:
    return {
        "message": f"Exception in callback {callback_name}()",
        "exception": exc,
        "handle": _Callback(callback_name),
    }


def _reset_10054() -> ConnectionResetError:
    return ConnectionResetError(None, "forcibly closed", None, 10054, None)


@pytest.mark.parametrize(
    "exc",
    [
        _reset_10054(),
        ConnectionAbortedError(None, "aborted", None, 10053, None),
        BrokenPipeError(32, "Broken pipe"),
    ],
    ids=["reset-10054", "aborted-10053", "broken-pipe"],
)
def test_peer_hangup_during_teardown_is_debug_only(exc, monkeypatch, caplog):
    loop = asyncio.new_event_loop()
    try:
        forwarded: list[dict] = []
        monkeypatch.setattr(loop, "default_exception_handler", forwarded.append)

        with caplog.at_level(logging.DEBUG):
            _gateway_loop_exception_handler(
                loop, _context(exc, "_ProactorBasePipeTransport._call_connection_lost"))

        assert forwarded == []
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
        assert [r for r in caplog.records if r.levelno == logging.DEBUG]
    finally:
        loop.close()


def test_peer_hangup_from_another_callback_still_reaches_default_handler(monkeypatch):
    loop = asyncio.new_event_loop()
    try:
        forwarded: list[dict] = []
        monkeypatch.setattr(loop, "default_exception_handler", forwarded.append)
        context = _context(_reset_10054(), "_SelectorSocketTransport._read_ready")

        _gateway_loop_exception_handler(loop, context)

        assert forwarded == [context]
    finally:
        loop.close()


def test_other_exception_type_from_connection_lost_still_reaches_default_handler(monkeypatch):
    loop = asyncio.new_event_loop()
    try:
        forwarded: list[dict] = []
        monkeypatch.setattr(loop, "default_exception_handler", forwarded.append)
        context = _context(
            ValueError("real bug"), "_ProactorBasePipeTransport._call_connection_lost")

        _gateway_loop_exception_handler(loop, context)

        assert forwarded == [context]
    finally:
        loop.close()


class _ProactorBasePipeTransport:
    """Same class and method name asyncio's Proactor transport uses, so the Handle repr matches."""

    def _call_connection_lost(self) -> None:
        raise _reset_10054()


def _run_teardown_flood(handler, count: int) -> None:
    loop = asyncio.new_event_loop()
    try:
        loop.set_exception_handler(handler)
        transport = _ProactorBasePipeTransport()
        for _ in range(count):
            loop.call_soon(transport._call_connection_lost)
        loop.run_until_complete(asyncio.sleep(0))
        loop.run_until_complete(asyncio.sleep(0))
    finally:
        loop.close()


def _callback_errors(caplog) -> list[logging.LogRecord]:
    return [
        r for r in caplog.records
        if r.levelno >= logging.WARNING and "Exception in callback" in r.getMessage()
    ]


def test_real_loop_teardown_flood_logs_no_callback_errors(caplog):
    """A burst of peer hangups on a live loop produces zero 'Exception in callback' errors."""
    with caplog.at_level(logging.WARNING):
        _run_teardown_flood(_gateway_loop_exception_handler, 12)

    assert _callback_errors(caplog) == []


def test_real_loop_teardown_flood_is_loud_without_the_filter(caplog):
    """Red control for the test above: the stock handler logs one ERROR per callback."""

    def stock_handler(loop, context):
        loop.default_exception_handler(context)

    with caplog.at_level(logging.WARNING):
        _run_teardown_flood(stock_handler, 12)

    assert len(_callback_errors(caplog)) == 12


@pytest.mark.platforms("windows")
def test_proactor_loop_teardown_flood_logs_no_callback_errors(caplog):
    loop = asyncio.ProactorEventLoop()
    try:
        loop.set_exception_handler(_gateway_loop_exception_handler)
        transport = _ProactorBasePipeTransport()
        for _ in range(12):
            loop.call_soon(transport._call_connection_lost)
        with caplog.at_level(logging.WARNING):
            loop.run_until_complete(asyncio.sleep(0))
            loop.run_until_complete(asyncio.sleep(0))
    finally:
        loop.close()

    assert _callback_errors(caplog) == []

# ---------------------------------------------------------------------
# End-to-end: task-level
# ---------------------------------------------------------------------
