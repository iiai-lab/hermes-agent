"""A native ticket presented within its TTL survives a saturated listener's own queueing.

Gateway saturation (thread pools full, the loop oversubscribed) used to consume the ticket's
30-second budget between the mint and the auth seam's redeem, so every /api endpoint answered
401 desktop-side. The listener now stamps when it first sees the request, and the TTL governs
mint -> presentation: a request the listener admitted in time redeems even when the redeem
itself runs late. This test holds the request behind the stamp past the TTL with the thread
pool's tokens exhausted, so the ticket path is pinned to neither.
"""
import asyncio
import json
from pathlib import Path
import time
from types import SimpleNamespace

import httpx
import pytest

from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle
from tests.waiting import async_wait_until


@pytest.mark.asyncio
async def test_ticket_presented_in_time_redeems_past_expiry_under_saturation(tmp_path, monkeypatch):
    from gateway.run_api import GatewayRuntimeAPI
    from gateway.runtime_bootstrap import TicketStore
    from hermes_cli import web_server

    (tmp_path / 'config.yaml').write_text(json.dumps({
        'model': {'provider': 'custom', 'default': 'saturation-fixture-model'}}))
    identity = str(tmp_path.resolve())
    handle = storage_handle(tmp_path)
    store = TicketStore('instance', frozenset({identity}))
    authority = SimpleNamespace(profile_id=identity, instance_id='instance', persistence=handle)
    runner = SimpleNamespace(
        _draining=False, _running=True, config=SimpleNamespace(multiplex_profiles=False),
        session_authority=authority, session_ticket_store=store,
        session_runtime_descriptor={'state': 'ready', 'instance_id': 'instance',
                                    'served_profiles': [{'profile_id': identity, 'home': identity}]})

    saved_state = {key: getattr(web_server.app.state, key, None)
                   for key in ('bound_host', 'bound_port', 'gateway_runner')}
    web_server.app.state.bound_host = '127.0.0.1'
    web_server.app.state.bound_port = 80
    web_server.app.state.gateway_runner = runner

    reached, release = asyncio.Event(), asyncio.Event()

    async def saturated_chain(scope, receive, send):
        # The listener already admitted (and stamped) this request; everything after this point
        # stands in for the saturated chain the redeem is stuck behind.
        reached.set()
        await release.wait()
        await web_server.app(scope, receive, send)

    limiter = None
    saved_tokens = None
    try:
        import anyio.to_thread
        limiter = anyio.to_thread.current_default_thread_limiter()
        saved_tokens = limiter.total_tokens
        limiter.total_tokens = 0  # every threadpool slot is taken: the ticket path needs none
        monkeypatch.setattr(TicketStore, 'TTL_SECONDS', 0.25)
        ticket = store.mint(profile_id=identity, subject='uid:fixture', purpose='native-http')
        minted_at = time.monotonic()
        api = GatewayRuntimeAPI(saturated_chain, runner, web_server.app)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api),
                                     base_url='http://127.0.0.1') as client:
            request = asyncio.create_task(
                client.get('/api/config', headers={'X-Hermes-Gateway-Ticket': ticket}))
            await asyncio.wait_for(reached.wait(), 5)
            # The chain holds the request past the ticket's TTL before the redeem runs.
            await async_wait_until(lambda: time.monotonic() - minted_at > 0.30, timeout=5)
            release.set()
            response = await asyncio.wait_for(request, 10)
        assert response.status_code == 200, (response.status_code, response.text)
        assert 'saturation-fixture-model' in response.text
        with pytest.raises(PermissionError):  # a redeemed grant is spent: single use holds
            store.redeem(ticket, profile_id=None, purpose='native-http')
    finally:
        release.set()
        if limiter is not None and saved_tokens is not None:
            limiter.total_tokens = saved_tokens
        for key, value in saved_state.items():
            if value is None:
                try:
                    delattr(web_server.app.state, key)
                except AttributeError:
                    pass
            else:
                setattr(web_server.app.state, key, value)
