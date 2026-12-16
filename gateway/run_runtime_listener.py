"""Runtime API listener startup, Webapp address-wait and late-bind retries, and the private-listener fallback."""
from __future__ import annotations

import asyncio
from contextlib import suppress
import errno
import logging
import sys
import time

# Log-record parity with gateway/run_runtime.py.
logger = logging.getLogger("gateway.run_runtime")

# A specific ``webapp.host`` (a LAN or tailnet address) may not be assigned to an interface yet when this
# gateway starts: Tailscale, Headscale or WireGuard hand the address to the interface a moment after their
# daemon reports ready, and a DHCP lease lands the same way. The bind then fails with EADDRNOTAVAIL, and
# the gateway keeps running with the Webapp off (see below) — nothing crashes, so no Restart= policy
# retries it and the address stays dark until someone restarts the gateway by hand. Wait, bounded, for the
# address to appear, then bind again. Only EADDRNOTAVAIL is waited out, so a busy port or a refused bind
# still reports at once. When even the wait runs out, a background task keeps trying the bind (the
# late-bind retry below): a 2026-12-17 reboot saw the tailnet address arrive 8–12 minutes in, minutes
# after this 20-second wait had already given up and left the Webapp dark until a manual restart.
WEBAPP_ADDRESS_WAIT_SECONDS = 20.0
_WEBAPP_ADDRESS_POLL_SECONDS = 0.5

# The startup wait covers seconds, but a tailnet daemon can leave its address dark for minutes. The
# late-bind retry starts WEBAPP_LATE_BIND_RETRY_FIRST_DELAY after the fallback and doubles its interval
# up to WEBAPP_LATE_BIND_RETRY_MAX_DELAY, so a still-dark address costs one interface check per interval
# (the same predicate the bind itself uses) and no bind attempt at all. WEBAPP_LATE_BIND_GIVE_UP_SECONDS
# bounds the whole effort: an address absent for an hour is a tunnel that is down, not late, and only a
# gateway restart revives a Webapp nobody could reach in the meantime anyway.
WEBAPP_LATE_BIND_RETRY_FIRST_DELAY = 30.0
WEBAPP_LATE_BIND_RETRY_MAX_DELAY = 600.0
WEBAPP_LATE_BIND_GIVE_UP_SECONDS = 3600.0
# Rebuilding the private listener after a failed swap: three quick tries, half a second apart. A
# loopback bind on an ephemeral port failing three times in a row is a broken interpreter, not
# contention, so past this the gateway is loud about being without a native listener.
_WEBAPP_LATE_BIND_RESTORE_ATTEMPTS = 3
_WEBAPP_LATE_BIND_RESTORE_GAP_SECONDS = 0.5


async def _wait_for_address_retry(runner, delay: float) -> None:
    """Sleep up to *delay* seconds for the address to appear, waking at once on shutdown."""
    shutdown_event = getattr(runner, "_shutdown_event", None)
    if isinstance(shutdown_event, asyncio.Event):
        if shutdown_event.is_set():
            return
        with suppress(TimeoutError):
            await asyncio.wait_for(shutdown_event.wait(), timeout=delay)
        return
    await asyncio.sleep(delay)


async def _close_listener_if_stopping(run_api, runner, handle) -> bool:
    """Close a freshly started listener if shutdown began while it was binding; True when closed."""
    from gateway.run_common import startup_should_abort
    if not startup_should_abort(runner):
        return False
    stop_api = getattr(run_api, "stop_gateway_api", None)
    if callable(stop_api):
        await stop_api(handle)
    return True


def _arm_webapp_late_bind_retry(run_api, runner, *, host, port, webapp):
    """Start the background task that rebinds the Webapp once its address lands on an interface."""
    task = getattr(runner, "_webapp_late_bind_retry_task", None)
    if task is not None and not task.done():
        return
    runner._webapp_late_bind_retry_task = asyncio.create_task(
        _webapp_late_bind_retry(run_api, runner, host=host, port=port, webapp=webapp),
        name="webapp-late-bind-retry")


async def _restore_private_listener(run_api, runner):
    """Rebuild main's private listener after a failed late-bind swap; None when nothing can serve."""
    from gateway.run_common import startup_should_abort
    for attempt in range(_WEBAPP_LATE_BIND_RESTORE_ATTEMPTS):
        if startup_should_abort(runner):
            return None
        try:
            return await _start_private_listener(run_api, runner)
        except (Exception, SystemExit) as exc:  # health: allow BLE001 -- a held pinned port or a failed config load is retried, then reported below
            logger.warning("Webapp: private listener restore attempt %d failed: %s", attempt + 1, exc)
            await _wait_for_address_retry(runner, _WEBAPP_LATE_BIND_RESTORE_GAP_SECONDS)
    logger.error("Webapp: late-bind retry could not restore the private listener;"
                 " native clients cannot attach until the gateway restarts")
    return None


def _report_late_bind_stopped(runner, exc, *, host, port, run_api):
    """End the late-bind retry on a failure waiting cannot heal, and say why the Webapp stays off."""
    reason = _webapp_unavailable_reason(exc, host=host, port=port, run_api=run_api)
    logger.warning("Webapp: late-bind retry stopped: %s", reason)
    runner.webapp_status = {"state": "unavailable", "url": None, "reason": reason}


def _publish_session_listener(runner, handle):
    """Publish *handle* as the gateway's session listener and its native dial origin."""
    runner.session_api = handle
    runner.session_runtime_descriptor['api_origin'] = handle.api_origin


async def _webapp_late_bind_retry(run_api, runner, *, host, port, webapp):
    """Keep trying the Webapp's bind after the startup wait gave up on EADDRNOTAVAIL.

    One process serves one listener (``run_api`` starts at most one), so a successful retry swaps the
    private fallback listener for the Webapp's: ``session_api`` is cleared first and republished with
    the new handle, which ``gateway.run_runtime.wait_gateway_runtime`` reads as a swap, not a vanished
    listener. A failed swap rebuilds the private listener before anything else. Only EADDRNOTAVAIL
    keeps the retry alive — a busy port, a refused companion bind, an unstorable browser credential
    or an auth gate without a sign-in provider will not heal by waiting, so the retry stops and the
    reason moves into ``webapp_status``.
    """
    from gateway.run_common import startup_should_abort
    from gateway.webapp_listener import bind_origin, dial_origin
    from hermes_platform.host.facts import has_interface_address

    deadline = time.monotonic() + WEBAPP_LATE_BIND_GIVE_UP_SECONDS
    delay = WEBAPP_LATE_BIND_RETRY_FIRST_DELAY
    attempts = 0
    capped = False
    while True:
        if startup_should_abort(runner):
            return
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        await _wait_for_address_retry(runner, min(delay, remaining))
        if startup_should_abort(runner):
            return
        if time.monotonic() >= deadline:
            break
        attempts += 1
        if not has_interface_address(host):
            # The same predicate run_api._bind_primary checks before the bind: a still-dark address
            # costs no bind attempt and nothing else in the gateway notices this retry.
            logger.debug("Webapp late-bind retry %d: %s is not assigned to any interface yet", attempts, host)
            if attempts == 1:
                logger.info("Webapp: %s is still not assigned to any interface;"
                            " the late-bind retry keeps trying every %.0fs", host, delay)
            elif delay >= WEBAPP_LATE_BIND_RETRY_MAX_DELAY and not capped:
                capped = True
                logger.info("Webapp: %s is still not assigned to any interface after %d late-bind retries;"
                            " retrying every %.0fs from now on", host, attempts, delay)
            delay = min(delay * 2, WEBAPP_LATE_BIND_RETRY_MAX_DELAY)
            continue
        # The address is on an interface now: swap the fallback listener for the Webapp's. The
        # single-listener slot means the private one stops first; session_api is cleared with it so
        # the runtime supervisor reads the gap as a swap, not a vanished listener.
        previous = runner.session_api
        runner.session_api = None
        try:
            stop_api = getattr(run_api, "stop_gateway_api", None)
            if previous is not None and callable(stop_api):
                await stop_api(previous)
            handle = await run_api.start_gateway_api(runner, host=host, port=port, webapp=webapp)
        except OSError as exc:
            if restored := await _restore_private_listener(run_api, runner):
                _publish_session_listener(runner, restored)
            if exc.errno == errno.EADDRNOTAVAIL and not isinstance(exc, run_api.ListenerAddressError):
                continue  # the address left the interface again between the check and the bind
            _report_late_bind_stopped(runner, exc, host=host, port=port, run_api=run_api)
            return
        except (Exception, SystemExit) as exc:  # health: allow BLE001 -- mirrors the startup fallback: any Webapp bind/credential/auth-gate failure ends the retry once the private listener is rebuilt
            if restored := await _restore_private_listener(run_api, runner):
                _publish_session_listener(runner, restored)
            _report_late_bind_stopped(runner, exc, host=host, port=port, run_api=run_api)
            return
        _publish_session_listener(runner, handle)
        runner.webapp_status = {"state": "serving", "url": dial_origin(host, port), "reason": None}
        if own := bind_origin(host, port):  # a specific address: the one a browser opens
            runner.webapp_status["address"] = own
        logger.info("Webapp: %s bound on the late-bind retry after %d attempt(s); serving %s",
                    f"{host}:{port}", attempts, runner.webapp_status["url"])
        return
    logger.warning("Webapp: %s never appeared within %.0f minutes; the late-bind retry gives up"
                   " (restart the gateway once the address is assigned)",
                   host, WEBAPP_LATE_BIND_GIVE_UP_SECONDS / 60)


class ApiPortError(ValueError):
    """``gateway.api_port`` is not a port: a configuration verdict, not a retryable fault."""


def private_listener_port() -> int:
    """``gateway.api_port`` for main's private loopback listener, else 0 (ephemeral).

    Pinning it lets an SSH ``PermitOpen`` rule or an OS sandbox allow only known loopback ports. A value that
    is not a port fails rather than falling back to a random port such a rule would block anyway.
    """
    from gateway.webapp_listener import configured_port
    from hermes_cli.config import load_config_readonly

    section = load_config_readonly().get("gateway")
    value = section.get("api_port") if isinstance(section, dict) else None
    # Not False or 0.0: equal to 0, but not a port.
    if value in (None, "", "0") or (type(value) is int and value == 0):
        return 0
    port = configured_port(value)
    if port is None:
        # No value in the message: an expanded ${VAR} may hold anything, and this lands in service logs.
        raise ApiPortError("gateway.api_port must be 0 or a port number (1-65535)")
    return port


def _start_private_listener(run_api, runner):
    """Main's private listener on 127.0.0.1, on ``gateway.api_port`` when pinned."""
    port = private_listener_port()
    return run_api.start_gateway_api(runner, **({"port": port} if port else {}))


def exit_on_invalid_api_port() -> None:
    """Exit EX_CONFIG (the generated units park on it) for a bad ``gateway.api_port``, before ``--replace``
    stops a running gateway for a launch that cannot start."""
    try:
        private_listener_port()
    except ApiPortError as exc:
        from gateway.restart import GATEWAY_FATAL_CONFIG_EXIT_CODE
        logger.error("Gateway exiting %d: %s", GATEWAY_FATAL_CONFIG_EXIT_CODE, exc)
        print(exc, file=sys.stderr, flush=True)
        raise SystemExit(GATEWAY_FATAL_CONFIG_EXIT_CODE) from None


async def _start_gateway_api_waiting_for_address(run_api, runner, *, host, port, webapp, wait_seconds):
    """Start the gateway's listener, waiting out a specific ``webapp.host`` an interface has not been given yet.

    A failed start leaves nothing behind (``start_gateway_api`` closes its listener and clears its
    runner), so retrying is safe. Only EADDRNOTAVAIL on an enabled Webapp with a specific
    non-loopback, non-wildcard address is retried: loopback/wildcard binds, a private listener,
    a busy port, a refused bind and the loopback companion's own failure (``ListenerAddressError``)
    are reported at once, as before. Returns ``None`` when shutdown or restart starts before the
    listener is published.
    """
    from gateway.run_common import startup_should_abort
    from gateway.webapp_listener import loopback_companion

    wait_for_address = wait_seconds > 0 and webapp is not None and bool(loopback_companion(host))
    deadline = time.monotonic() + wait_seconds
    warned = False

    async def _start():
        # Without the Webapp the listener is main's: the same call, a private port (ephemeral unless pinned).
        return await (run_api.start_gateway_api(runner, host=host, port=port, webapp=webapp)
                      if webapp is not None else _start_private_listener(run_api, runner))

    while True:
        if startup_should_abort(runner):
            return None
        try:
            handle = await _start()
        except run_api.ListenerAddressError:
            raise  # the loopback socket beside a specific address: its address does not appear later
        except OSError as exc:
            if startup_should_abort(runner):
                return None
            remaining = deadline - time.monotonic()
            if not wait_for_address or exc.errno != errno.EADDRNOTAVAIL or remaining <= 0:
                raise
            if not warned:
                logger.warning("Webapp: %s is not assigned to any interface yet; retrying for up to %.0fs",
                               host, remaining)
                warned = True
            await _wait_for_address_retry(runner, min(_WEBAPP_ADDRESS_POLL_SECONDS, remaining))
        else:
            if await _close_listener_if_stopping(run_api, runner, handle):
                return None
            return handle


def _webapp_unavailable_reason(exc: BaseException, *, host: str, port: int, run_api) -> str:
    """Format the operator-facing reason when Webapp startup falls back to the private listener."""
    from gateway.webapp_listener import BrowserCredentialError, loopback_companion

    if isinstance(exc, SystemExit):
        return str(exc.code).strip()  # the gate's own message names the fix
    if isinstance(exc, BrowserCredentialError):
        return str(exc)  # names the file and why it cannot be stored
    if isinstance(exc, OSError) and exc.filename:  # the browser credential's file, not the port
        return f"could not use {exc.filename} ({exc.strerror or exc})"
    cause = (exc.strerror or exc) if isinstance(exc, OSError) else exc
    # Only the specific address itself; a loopback socket that cannot bind (``::1`` with IPv6
    # loopback off) keeps the OS's words.
    if (loopback_companion(host) and isinstance(exc, OSError) and exc.errno == errno.EADDRNOTAVAIL
            and not isinstance(exc, run_api.ListenerAddressError)):
        cause = "the address is not assigned to any network interface on this machine"
    # A specific address's loopback socket names its own address (run_api.ListenerAddressError).
    address = getattr(exc, "address", None) or f"{host}:{port}"
    return f"could not listen on {address} ({cause})"


async def start_gateway_runtime_api(runner, *, address_wait: float = WEBAPP_ADDRESS_WAIT_SECONDS):
    from gateway import run_api, run_runtime
    from gateway.run_common import startup_should_abort
    from gateway.webapp_listener import (
        STARTING, bind_origin, browser_session_token, dial_origin, listener_plan, loopback_companion,
        register_control_verbs,
    )
    from hermes_constants import get_hermes_home
    home = get_hermes_home()
    # The bootstrap registered these before its control socket answered; a runner started without it
    # (an embedded gateway) gets them here, before the listener's slow start.
    register_control_verbs(runner, home)
    host, port, webapp, unusable = listener_plan(home)
    # A webapp: block that asks for the Webapp but cannot be used is reported with its reason.
    runner.webapp_status = ({"state": "unavailable", "url": None, "reason": unusable} if unusable
                            else {"state": "off", "url": None, "reason": None} if webapp is None
                            else dict(STARTING))
    try:
        # Without the Webapp the listener is main's: the same call, a private port (ephemeral unless pinned).
        handle = await _start_gateway_api_waiting_for_address(
            run_api, runner, host=host, port=port, webapp=webapp, wait_seconds=address_wait)
    except (Exception, SystemExit) as exc:  # health: allow BLE001 -- Webapp listener bind/credential/auth-gate failures intentionally fall back to the private listener and record the reason in webapp_status
        if startup_should_abort(runner):
            runner.session_api = None
            return
        if webapp is None:
            raise
        # The Webapp's listener could not start (port taken, address unavailable, its browser credential
        # not storable in the home, or the dashboard's auth gate exiting on a wildcard bind with no
        # sign-in provider): native clients still need this gateway, so it keeps main's private
        # listener and reports why the Webapp is not served.
        reason = _webapp_unavailable_reason(exc, host=host, port=port, run_api=run_api)
        logger.error("Webapp unavailable: %s", reason)
        runner.webapp_status = {"state": "unavailable", "url": None, "reason": reason}
        # Open tabs keep sending their credential to whatever answers on the Webapp's port, and that
        # is not this gateway now. Replace it, so one captured there never opens this gateway; the
        # tabs sign in again once the Webapp is back.
        try:
            browser_session_token(home, rotate=True)
        except OSError as write_error:
            logger.warning("Could not replace the Webapp's browser credential: %s", write_error)
        fallback = await _start_private_listener(run_api, runner)
        if await _close_listener_if_stopping(run_api, runner, fallback):
            runner.session_api = None
            return
        runner.session_api = fallback
        if (loopback_companion(host) and isinstance(exc, OSError) and exc.errno == errno.EADDRNOTAVAIL
                and not isinstance(exc, run_api.ListenerAddressError)):
            # The startup wait ran out on the Webapp's own address: a tailnet or DHCP assignment can
            # still land minutes from now while this gateway keeps serving, so keep trying to bind
            # in the background instead of leaving the Webapp dark until someone restarts it.
            _arm_webapp_late_bind_retry(run_api, runner, host=host, port=port, webapp=webapp)
    else:
        if handle is None:
            runner.session_api = None
            return
        runner.session_api = handle
        if webapp is not None:
            runner.webapp_status = {"state": "serving", "url": dial_origin(host, port), "reason": None}
            if own := bind_origin(host, port):  # a specific address: the one a browser opens
                runner.webapp_status["address"] = own
    runner.session_runtime_descriptor['api_origin'] = runner.session_api.api_origin
    for authority in run_runtime._authorities(runner):
        await run_runtime._recover_profile_bot_mailbox(runner, authority)
