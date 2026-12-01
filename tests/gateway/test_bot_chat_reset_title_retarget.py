"""A "Bot Chat" title left on a session_reset ancestor delivers to the living local continuation.

``lineage.tip`` walks compression only, so a ``/new`` child (and that child's compression tip)
stays off the walk. The title still names the dead ancestor while the same local route's session
store names the live tip. Delivery used to refuse ``admission_conflict``. It now lands on the
live tip. A pin that names some other session is still ``admission_conflict``.
"""
from pathlib import Path

import pytest

from gateway.session import SessionEntry
from gateway.session_authorities import served_profile_name
from gateway.session_bot import deliver
from persistence.authority.runtime import Compress, PreparedMutation
from persistence.core.errors import AuthorityRefusal
from persistence_assembly import store_location
from tests.fixtures.storage_read import session_row
from tests.gateway import test_peer_dm_bot_chat_headless as _headless_gateway
from tests.gateway.test_bot_chat_unadoptable_local_title import _deliver
from tests.waiting import async_wait_until

headless = _headless_gateway.headless


def _point_route_at(authority, route, tip):
    """The live gateway's routing index names *tip* (what ``/new`` then compression left in memory)."""
    store = authority.runner.session_store
    with store._lock:
        store._ensure_loaded_locked()
        entry = store._entries[route]
        entry.session_id = tip


def _compress(db, authority, logical):
    row = session_row(db, logical)
    ask = dict(principal_id=db.bindings.receipt(logical).principal_id, session_id=logical,
               request_id='compress-living-tip', expected_revision=row['runtime_revision'],
               command=Compress(), expected_generation=row['runtime_generation'])
    snapshot = db.runtime.prepare_mutation(authority.epoch, **ask)
    prepared = PreparedMutation(snapshot, {'in_place': False, 'messages': [{'role': 'user', 'content': 'later'}]})
    return db.runtime.mutate(authority.epoch, **ask, prepared=prepared, owner=None).result['target_session_id']


async def _reset_bot_chat(headless):
    """Mint a Bot Chat, end it ``session_reset`` with the title still on it, and continue the same
    local route through a reset child and that child's compression tip."""
    authority = headless.authority
    db = authority.persistence
    first = await _deliver(authority, 'a')
    logical = first['session_id']
    await async_wait_until(
        lambda: not db.admissions.list(session_id=logical, pending_only=True), timeout=10, interval=.05)
    receipt = db.bindings.receipt(logical)
    parent = str(receipt.current_target)
    route = receipt.route
    old = SessionEntry.from_dict(dict(receipt.entry))
    child = '20260101_000000_0a1b2c'
    reset = SessionEntry(old.session_key, child, old.created_at, old.updated_at, origin=old.origin,
                         platform=old.platform, chat_type=old.chat_type, is_fresh_reset=True)
    db.bindings.reset_target(epoch=authority.epoch, parent_session_id=parent, entry=reset.to_dict())
    tip = _compress(db, authority, logical)
    titled = db.sessions.get_by_title('Bot Chat')
    assert titled is not None and titled.session_id == parent
    assert session_row(db, parent)['end_reason'] == 'session_reset'
    assert db.lineage.tip(parent) == parent, 'compression tip must not walk a session_reset child'
    assert db.lineage.tip(child) == tip and tip not in (parent, child)
    assert session_row(db, tip)['session_key'] == route
    _point_route_at(authority, route, tip)
    return logical, parent, tip


def _admitted_target(db, logical, key):
    rows = db.admissions.list(session_id=logical, pending_only=False)
    return next(row.payload['local_automation_v1']['target']
                for row in rows if row.request_id == 'bot:' + key * 32)


@pytest.mark.asyncio
async def test_a_reset_ancestor_title_delivers_to_the_living_tip(headless):
    db = headless.authority.persistence
    logical, parent, tip = await _reset_bot_chat(headless)
    record = await _deliver(headless.authority, 'b')
    assert record['session_id'] == logical, record
    assert _admitted_target(db, logical, 'b') == tip
    assert db.sessions.get_by_title('Bot Chat').session_id == tip
    assert session_row(db, parent)['title'].startswith('Bot Chat (')
    assert db.lineage.tip(parent) == parent


@pytest.mark.asyncio
async def test_a_pin_of_the_reset_ancestor_still_reaches_the_living_tip(headless):
    db = headless.authority.persistence
    logical, parent, tip = await _reset_bot_chat(headless)
    home = Path(store_location(db.scope)).parent.resolve()
    record = await deliver(_headless_gateway._local_owner(headless.authority), dict(
        id='c' * 32, profile=served_profile_name(home), message='cron beat', session_id=parent))
    assert record['session_id'] == logical, record
    assert _admitted_target(db, logical, 'c') == tip


@pytest.mark.asyncio
async def test_bot_chat_tip_names_the_living_tip_while_the_title_is_on_the_reset_ancestor(headless):
    """Cron discovery (_bot_chat_tip / find_canonical_live_owner) must pin the living tip,
    not the session_reset ancestor that still holds the canonical title."""
    from tools.bot_live_delivery import _bot_chat_tip
    db = headless.authority.persistence
    _logical, parent, tip = await _reset_bot_chat(headless)
    home = db.scope.profile_dir
    assert db.sessions.get_by_title('Bot Chat').session_id == parent
    assert _bot_chat_tip(home) == tip


@pytest.mark.asyncio
async def test_a_pin_of_an_unrelated_session_is_still_admission_conflict(headless):
    db = headless.authority.persistence
    logical, _parent, tip = await _reset_bot_chat(headless)
    home = Path(store_location(db.scope)).parent.resolve()
    with pytest.raises(AuthorityRefusal) as refused:
        await deliver(_headless_gateway._local_owner(headless.authority), dict(
            id='d' * 32, profile=served_profile_name(home), message='cron beat',
            session_id='20260101_000000_unrelated'))
    assert refused.value.reason == 'admission_conflict'
    assert _admitted_target(db, logical, 'a') != '20260101_000000_unrelated'
    assert db.sessions.get(tip) is not None


@pytest.mark.asyncio
async def test_the_title_move_runs_off_the_owner_loop(headless, monkeypatch):
    """The two-write title move (rename the ancestor, title the tip) is a ledger write: it must run
    in a worker thread, not on the owner loop (N90)."""
    import threading
    from gateway import session_bot
    logical, _parent, _tip = await _reset_bot_chat(headless)
    threads = []
    real = session_bot._place_bot_chat_title

    def spy(*args, **kwargs):
        threads.append(threading.current_thread())
        return real(*args, **kwargs)
    monkeypatch.setattr(session_bot, '_place_bot_chat_title', spy)
    record = await _deliver(headless.authority, 'e')
    assert record['session_id'] == logical, record
    assert threads and all(t is not threading.main_thread() for t in threads)


@pytest.mark.asyncio
async def test_a_pin_of_the_reset_ancestor_is_delivered_after_the_title_already_moved(headless):
    """An intent written before the title moved keeps its ancestor pin on every retry. Once the
    title is on the living tip the pin must still reach it, not refuse ``admission_conflict``."""
    db = headless.authority.persistence
    logical, parent, tip = await _reset_bot_chat(headless)
    first = await _deliver(headless.authority, 'f')  # moves the title to the living tip
    assert first['session_id'] == logical
    assert db.sessions.get_by_title('Bot Chat').session_id == tip
    home = Path(store_location(db.scope)).parent.resolve()
    record = await deliver(_headless_gateway._local_owner(headless.authority), dict(
        id='9' * 32, profile=served_profile_name(home), message='cron retry', session_id=parent))
    assert record['session_id'] == logical, record
    assert _admitted_target(db, logical, '9') == tip


@pytest.mark.asyncio
async def test_a_named_tip_keeps_its_name_and_still_receives_the_delivery(headless):
    """The title move never overwrites a name the living tip already carries (the user's rename or
    an auto-title): delivery reaches the tip and the title stays on the reset ancestor."""
    db = headless.authority.persistence
    logical, parent, tip = await _reset_bot_chat(headless)
    db.sessions.set_title(tip, 'My own notes')
    record = await _deliver(headless.authority, '8')
    assert record['session_id'] == logical, record
    assert _admitted_target(db, logical, '8') == tip
    assert session_row(db, tip)['title'] == 'My own notes'
    assert db.sessions.get_by_title('Bot Chat').session_id == parent


@pytest.mark.asyncio
async def test_an_archived_tip_is_not_a_living_continuation(headless):
    """A user-archived tip is retired (the title lookup skips it). Delivery is refused as before
    (``admission_conflict``) instead of moving the canonical title onto it, which would drop the
    Bot Chat from the title lookup and split the next beats across two chats."""
    db = headless.authority.persistence
    _logical, parent, tip = await _reset_bot_chat(headless)
    db.sessions.set_archived(tip, True)
    with pytest.raises(AuthorityRefusal) as refused:
        await _deliver(headless.authority, '7')
    assert refused.value.reason == 'admission_conflict'
    assert db.sessions.get_by_title('Bot Chat').session_id == parent
    assert session_row(db, tip)['title'] != 'Bot Chat'


@pytest.mark.asyncio
async def test_an_auto_archived_tip_is_still_a_living_continuation(headless):
    """The idle sweep's auto-archive is undone by re-activation (the title lookup keeps such a row),
    so delivery still reaches the tip, unlike a tip the user archived on purpose."""
    db = headless.authority.persistence
    logical, _parent, tip = await _reset_bot_chat(headless)
    db.maintenance.auto_archive_lineage(tip)
    assert session_row(db, tip)['auto_archived']
    record = await _deliver(headless.authority, '6')
    assert record['session_id'] == logical, record
    assert _admitted_target(db, logical, '6') == tip


@pytest.mark.asyncio
async def test_a_closed_but_not_archived_tip_is_still_a_living_continuation(headless):
    """A tip the user only closed (``tui_close``) is resumable: the first admitted turn reopens it,
    as on the non-reset path. Delivery reaches it and the canonical title moves onto it."""
    db = headless.authority.persistence
    logical, _parent, tip = await _reset_bot_chat(headless)
    db.sessions.end(tip, 'tui_close')
    record = await _deliver(headless.authority, '5')
    assert record['session_id'] == logical, record
    assert _admitted_target(db, logical, '5') == tip
    assert db.sessions.get_by_title('Bot Chat').session_id == tip
