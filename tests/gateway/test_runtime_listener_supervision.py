"""A dead session listener must never leave a ready gateway behind."""
import asyncio
import faulthandler
import os
import sys
import types

import pytest


@pytest.fixture(scope="module", autouse=True)
def _dump_every_thread_on_hang(request):
    """This file once hit CI's 600 s per-file SIGKILL in its third test, which leaves no stack at all.

    The file takes ~5 s idle and ~17 s at load average 500, so a module still running at 240 s is
    a hang: print every thread's stack and exit, so the log names what start_gateway blocked on.
    Module scope covers each test's event-loop teardown too.
    """
    # pytest's fd capture would swallow the dump with the killed process: write to the real stderr.
    capman = request.config.pluginmanager.getplugin("capturemanager")
    with capman.global_and_fixture_disabled():
        real_stderr = os.dup(sys.stderr.fileno())
    faulthandler.dump_traceback_later(240, exit=True, file=real_stderr)
    try:
        yield
    finally:
        faulthandler.cancel_dump_traceback_later()
        os.close(real_stderr)


@pytest.mark.asyncio
@pytest.mark.parametrize('listener_failure', [False, True])
async def test_runtime_wait_observes_listener_exit(tmp_path, listener_failure):
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner
    from gateway import run_runtime, run_runtime_listener
    from gateway.runtime_ownership import process_ownership
    from hermes_constants import get_hermes_home

    process_ownership.reserve([get_hermes_home()])
    runner = GatewayRunner(GatewayConfig())
    waiter = None
    try:
        await run_runtime.initialize_gateway_runtime(runner)
        from gateway.control_socket import GatewayControlServer
        runner.session_control_server = GatewayControlServer()
        assert await runner.session_control_server.start()
        await run_runtime_listener.start_gateway_runtime_api(runner)
        assert await runner.start()
        run_runtime.publish_gateway_runtime_ready(runner)
        waiter = asyncio.create_task(run_runtime.wait_gateway_runtime(runner))
        if listener_failure:
            # Stop the actual listener independently of the runner lifecycle.
            runner.session_api.server.should_exit = True
            with pytest.raises(RuntimeError, match='session API stopped unexpectedly'):
                await asyncio.wait_for(waiter, 10)
            assert runner.session_runtime_descriptor['state'] != 'ready'
            assert not runner.session_runtime_descriptor['capabilities']
        else:
            await runner.stop()
            await asyncio.wait_for(waiter, 10)
    finally:
        if waiter is not None and not waiter.done():
            waiter.cancel()
            await asyncio.gather(waiter, return_exceptions=True)
        await runner.stop()
        await runner.session_control_server.stop()
        process_ownership.close()


@pytest.mark.asyncio
async def test_listener_failure_stops_bootstrap_background_threads(monkeypatch):
    import threading
    from gateway import run_bootstrap, run_runtime
    from gateway.config import GatewayConfig
    from hermes_constants import get_hermes_home

    get_hermes_home().chmod(0o700)
    stopped = threading.Event()
    threads = []

    def start_owned_threads(runner):
        for _ in range(2):
            thread = threading.Thread(target=stopped.wait, daemon=True)
            thread.start()
            threads.append(thread)
        return stopped, None, *threads

    publish = run_runtime.publish_gateway_runtime_ready

    def fail_after_ready(runner):
        publish(runner)
        runner.session_api.server.should_exit = True

    monkeypatch.setattr(run_bootstrap, '_start_gateway_start_cron_and_housekeeping', start_owned_threads)
    monkeypatch.setattr(run_runtime, 'publish_gateway_runtime_ready', fail_after_ready)
    try:
        with pytest.raises(RuntimeError, match='session API stopped unexpectedly'):
            await asyncio.wait_for(run_bootstrap.start_gateway(GatewayConfig()), 20)
        assert threads
        assert stopped.is_set(), 'listener failure skipped background-writer shutdown'
        assert all(not thread.is_alive() for thread in threads)
    finally:
        stopped.set()
        for thread in threads:
            thread.join(timeout=2)


# --- the Webapp late-bind retry swaps the listeners (gateway/run_runtime_listener.py): the
# --- supervisor must read the swap as deliberate, not as a vanished listener


def _swap_runner(shutdown, serve_gate, *, draining=False):
    async def wait_for_shutdown():
        await shutdown.wait()

    return types.SimpleNamespace(_draining=draining, session_runtime_descriptor={},
                                 wait_for_shutdown=wait_for_shutdown, session_api=None)


async def _serve_until(gate):
    await gate.wait()


@pytest.mark.asyncio
async def test_a_late_webapp_bind_swap_is_not_a_vanished_listener():
    from gateway import run_runtime

    shutdown, old_gate = asyncio.Event(), asyncio.Event()
    runner = _swap_runner(shutdown, old_gate)
    # The watcher parks on the first listener's task before anything else happens.
    first = asyncio.create_task(_serve_until(old_gate))
    runner.session_api = types.SimpleNamespace(task=first)
    waiter = asyncio.create_task(run_runtime.wait_gateway_runtime(runner))
    await asyncio.sleep(0)
    runner.session_api = None          # the late-bind retry clears the slot for its swap
    old_gate.set()                     # the old listener ends mid-swap
    new_gate = asyncio.Event()
    second = asyncio.create_task(_serve_until(new_gate))
    runner.session_api = types.SimpleNamespace(task=second)   # the retry republishes the Webapp's
    shutdown.set()                     # shutdown lands once the swap is done
    await asyncio.wait_for(waiter, 5)  # no RuntimeError: the gap was a swap, not a fault
    for task in (first, second):
        task.cancel()
    await asyncio.gather(first, second, return_exceptions=True)


@pytest.mark.asyncio
@pytest.mark.parametrize('draining', [False, True])
async def test_an_unreplaced_listener_death_stays_fatal(draining):
    from gateway import run_runtime

    shutdown, gate = asyncio.Event(), asyncio.Event()
    runner = _swap_runner(shutdown, gate, draining=draining)
    listener = asyncio.create_task(_serve_until(gate))
    runner.session_api = types.SimpleNamespace(task=listener)
    waiter = asyncio.create_task(run_runtime.wait_gateway_runtime(runner))
    await asyncio.sleep(0)
    gate.set()
    if draining:
        shutdown.set()
        await asyncio.wait_for(waiter, 5)
    else:
        with pytest.raises(RuntimeError, match='session API stopped unexpectedly'):
            await asyncio.wait_for(waiter, 5)
        assert runner.session_runtime_descriptor == {'state': 'failed', 'capabilities': []}
    listener.cancel()
    await asyncio.gather(listener, return_exceptions=True)
