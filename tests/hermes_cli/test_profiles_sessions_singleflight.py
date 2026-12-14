"""Single-flight + TTL cache on the profiles session aggregate.

Desktop's refresh bursts fire 14 identical ``GET /api/profiles/sessions`` calls at
once; each opened EVERY profile's state.db, so overlapping scans starved the
gateway's CPU (6-12s CPU per 5s wall). The aggregate's payload build now runs
behind a single-flight cache: concurrent identical reads share ONE scan, the TTL
reuses it briefly, a mutating route invalidates it explicitly, and the
conditional ETag treatment stays per request on top.

The cache key carries the RESOLVED targets (the profile-name sequence the
caller's scope produced), so two calls with different ``?profile=`` scopes never
share a payload — a cross-scope share would be an authorization breach, not a
shortcut.
"""

import threading

import pytest


@pytest.fixture(autouse=True)
def _cached_client(monkeypatch, _isolate_hermes_home):
    try:
        from starlette.testclient import TestClient
    except ImportError:
        pytest.skip("fastapi/starlette not installed")

    import hermes_state
    from hermes_constants import get_hermes_home
    from hermes_cli.web_routers import profiles
    from hermes_cli.web_server import app, _SESSION_HEADER_NAME, _SESSION_TOKEN

    monkeypatch.setattr(hermes_state, "DEFAULT_DB_PATH", get_hermes_home() / "state.db")

    client = TestClient(app)
    client.headers[_SESSION_HEADER_NAME] = _SESSION_TOKEN

    profiles.invalidate_profiles_sessions_cache()
    yield client
    profiles.invalidate_profiles_sessions_cache()


@pytest.fixture()
def _seed_home():
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_messages, seed_session

    def seed(*ids, pinned=False):
        with open_persistence(profile_scope()) as store:
            for sid in ids:
                seed_session(store, sid, "cli")
                seed_messages(store, sid, {"role": "user", "content": "hi"})
                if pinned:
                    store.sessions.set_pinned(sid, True)

    return seed


def _count_scans(monkeypatch):
    """Count _read_profile_db calls, patched in place; (calls list, restore no-op)."""
    from hermes_cli.web_routers import profiles

    calls = []
    original = profiles._read_profile_db

    def counting(name, home, errors, fn, *args, **kwargs):
        calls.append(name)
        return original(name, home, errors, fn, *args, **kwargs)

    monkeypatch.setattr(profiles, "_read_profile_db", counting)
    return calls


def _get(client, query=""):
    response = client.get(f"/api/profiles/sessions?profile=all&min_messages=0{query}")
    assert response.status_code == 200
    return response


def test_concurrent_identical_reads_share_one_scan_per_profile(_cached_client, _seed_home, monkeypatch):
    """試験A: 14 identical concurrent GETs -> ONE scan of the sole profile; a
    second burst inside the TTL scans zero times."""
    _seed_home("sf-a1", "sf-a2")
    calls = _count_scans(monkeypatch)

    url = "/api/profiles/sessions?profile=all&min_messages=0&limit=200&offset=0"
    results: list = [None] * 14

    def worker(i):
        results[i] = _cached_client.get(url)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(14)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(60)
    assert all(r is not None and r.status_code == 200 for r in results)
    assert calls == ["default"], f"one scan of the only profile expected, got {calls}"

    calls.clear()
    for _ in range(2):
        r = _cached_client.get(url)
        assert r.status_code == 200
    assert calls == [], "a TTL-hit second round must not re-scan"


def test_different_query_params_are_different_cache_keys(_cached_client, _seed_home, monkeypatch):
    """試験B: a changed limit / order / archived / search each scans again."""
    _seed_home("sf-b1", "sf-b2")
    calls = _count_scans(monkeypatch)

    first = _get(_cached_client, "&limit=1&offset=0&order=created")
    assert calls == ["default"]
    assert len(first.json()["sessions"]) == 1
    calls.clear()

    for query in ("&limit=2&offset=0&order=created",
                  "&limit=1&offset=1&order=created",
                  "&limit=1&offset=0&order=recent",
                  "&limit=1&offset=0&order=created&archived=include",
                  "&limit=1&offset=0&order=created&search=sf-b"):
        _get(_cached_client, query)
        # calls was cleared before this iteration: this read's own single scan.
        assert calls == ["default"], f"a changed query must scan again: {query}"
        calls.clear()

    # The original query is still inside its TTL: no further scan.
    _get(_cached_client, "&limit=1&offset=0&order=created")
    assert calls == []


def test_profile_scope_isolation_never_shares_a_payload(_cached_client, _seed_home, monkeypatch):
    """試験C: a ?profile=default (scoped) call and the all-profiles call resolve
    different targets, so they never share a payload; the scoped call answers
    only its own rows and its own total."""
    _seed_home("sf-c1", "sf-c2")
    calls = _count_scans(monkeypatch)

    all_rows = _get(_cached_client).json()
    assert calls == ["default"]
    assert {row["id"] for row in all_rows["sessions"]} == {"sf-c1", "sf-c2"}

    calls.clear()
    # A differently scoped read (different resolved targets + different profile
    # param + different limit): a separate cache entry, so it scans again even
    # inside the first read's TTL.
    scoped = _cached_client.get("/api/profiles/sessions?profile=default&min_messages=0&limit=500")
    assert scoped.status_code == 200
    assert calls == ["default"], "a different resolved-target key must scan again"
    assert {row["id"] for row in scoped.json()["sessions"]} == {"sf-c1", "sf-c2"}
    assert scoped.json()["profile_totals"] == all_rows["profile_totals"]

    calls.clear()
    _get(_cached_client)
    # The FIRST all-profiles payload is still inside its TTL, so this read is a
    # cache hit of that entry — and NOT a share with the scoped call (which the
    # scan above already proved: the scoped read scanned again).
    assert calls == [], "the all-profiles payload must be reused within its TTL"


def test_errors_payload_is_not_cached(_cached_client, _seed_home, monkeypatch):
    """試験D: a 200 carrying errors[] is not cached; the next read re-scans."""
    from hermes_cli.web_routers import profiles

    _seed_home("sf-d1")
    calls = _count_scans(monkeypatch)
    url = "/api/profiles/sessions?profile=all&min_messages=0"

    first = _cached_client.get(url)
    assert first.status_code == 200
    assert calls == ["default"]
    assert first.json()["errors"] == [], "the seeded store must read cleanly first"
    assert {row["id"] for row in first.json()["sessions"]} == {"sf-d1"}

    # A mutation invalidates the cache; the next scan FAILS and the 200 carries errors[].
    profiles.invalidate_profiles_sessions_cache()
    original = profiles._read_profile_db

    def failing(name, home, errors, fn, *a, **kw):
        errors.append({"profile": name, "error": "boom"})

    monkeypatch.setattr(profiles, "_read_profile_db", failing)
    failed = _cached_client.get(url)
    assert failed.status_code == 200
    assert any(err["error"] == "boom" for err in failed.json()["errors"]), failed.json()
    assert failed.json()["sessions"] == []

    # Restore the real scan: the failure must NOT have been cached, so this
    # read re-scans (instead of serving the failed page for the whole TTL)
    # and reports no errors.
    monkeypatch.setattr(profiles, "_read_profile_db", original)
    calls.clear()
    recovered = _cached_client.get(url)
    assert recovered.status_code == 200
    assert recovered.json()["errors"] == [], "a cached failure would have kept errors[] for the whole TTL"
    assert {row["id"] for row in recovered.json()["sessions"]} == {"sf-d1"}
    assert calls == ["default"], "the failed read must not have been cached"


def test_mutation_invalidates_within_ttl(_cached_client, _seed_home, monkeypatch):
    """試験E: a delete inside the TTL is reflected by the next GET."""
    from hermes_cli.web_routers import profiles

    _seed_home("sf-e1", "sf-e2")
    _count_scans(monkeypatch)  # the mutation must land on a payload this read cached
    url = "/api/profiles/sessions?profile=all&min_messages=0&limit=500"
    assert "sf-e1" in {row["id"] for row in _cached_client.get(url).json()["sessions"]}

    snapshot = _cached_client.get("/api/sessions/sf-e1/mutation-snapshot").json()
    deleted = _cached_client.delete("/api/sessions/sf-e1", params={
        "request_id": "sf-e-del", "expected_revision": snapshot["runtime_revision"],
        "expected_generation": snapshot["runtime_generation"]})
    assert deleted.status_code == 200, deleted.json()

    remaining = _cached_client.get(url).json()["sessions"]
    assert "sf-e1" not in {row["id"] for row in remaining}, "a deleted row must vanish inside the TTL"


def test_conditional_304_still_served_from_cache(_cached_client, _seed_home, monkeypatch):
    """試験F: within the TTL a cache hit still honors If-None-Match -> 304."""
    _seed_home("sf-f1")
    calls = _count_scans(monkeypatch)

    first = _get(_cached_client, "&limit=1&offset=0&order=created")
    etag = first.headers["etag"]

    again = _cached_client.get("/api/profiles/sessions?profile=all&min_messages=0&limit=1&offset=0&order=created",
                               headers={"If-None-Match": etag})
    assert again.status_code == 304
    assert again.content == b""
    assert again.headers["etag"] == etag
    assert calls == ["default"], "a 304 off the cached payload must not re-scan"


def test_ttl_zero_scans_every_time(_cached_client, _seed_home, monkeypatch):
    """試験G: TTL<=0 is the pass-through switch."""
    from hermes_cli.web_routers import profiles

    monkeypatch.setattr(profiles, "_PROFILES_SESSIONS_CACHE_TTL_SECONDS", 0)
    _seed_home("sf-g1")
    calls = _count_scans(monkeypatch)

    _get(_cached_client)
    _get(_cached_client)
    assert calls == ["default", "default"], "a disabled TTL must scan every time"
