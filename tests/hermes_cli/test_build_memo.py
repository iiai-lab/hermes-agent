"""Behavior tests for the per-build memo scope (``hermes_cli.build_memo``).

Covers:
(a) Call-count upper bounds inside ``build_model_options_payload`` for the memoized
    targets (``list_providers``, ``_home_layer``, ``load_pool``,
    ``get_env_value_prefer_dotenv`` / ``get_env_prefer_dotenv``, ``_load_auth_store``).
(b) Result equivalence between memo-scoped and unscoped ``build_model_options_payload``
    (JSON comparison including provider row count, content, and ordering).
(c) Unscoped calls impose no memo caching, and expired scopes (including contexts copied
    to background threads via ``copy_context()``) never reuse stale memo entries.
(d) Writes via ``_save_auth_store`` inside an active scope invalidate auth/pool memos
    so subsequent reads observe the updated values, and returned mutable structures
    are isolated against caller mutation.
"""

from __future__ import annotations

import contextlib
import functools
import json
import threading
from contextvars import copy_context
from pathlib import Path
from unittest.mock import patch

import pytest

from hermes_cli.build_memo import build_memo_scope, current_build_memo
from hermes_cli.inventory import build_model_options_payload, load_picker_context


@pytest.fixture
def memo_env(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with deterministic offline provider/config/auth state."""
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(home))

    (home / "config.yaml").write_text(
        "model:\n"
        "  provider: openrouter\n"
        "  default: openai/gpt-4o\n"
        "providers:\n"
        "  custom_lab:\n"
        "    name: Custom Lab\n"
        "    base_url: http://127.0.0.1:9999/v1\n"
        "    default_model: lab-model-1\n"
        "    discover_models: false\n",
        encoding="utf-8",
    )
    (home / ".env").write_text(
        "OPENROUTER_API_KEY=sk-or-test-111111\n"
        "OPENAI_API_KEY=sk-openai-test-222222\n"
        "ANTHROPIC_API_KEY=sk-ant-test-333333\n",
        encoding="utf-8",
    )
    (home / "auth.json").write_text(
        json.dumps(
            {
                "version": 1,
                "active_provider": "openrouter",
                "providers": {},
                "credential_pool": {
                    "openrouter": [
                        {
                            "id": "or1",
                            "label": "OPENROUTER_API_KEY",
                            "auth_type": "api_key",
                            "priority": 0,
                            "source": "env:OPENROUTER_API_KEY",
                        }
                    ],
                    "openai-api": [
                        {
                            "id": "oa1",
                            "label": "OPENAI_API_KEY",
                            "auth_type": "api_key",
                            "priority": 0,
                            "source": "env:OPENAI_API_KEY",
                        }
                    ],
                },
            }
        ),
        encoding="utf-8",
    )
    # Seed minimal models_dev and model_catalog caches so the build runs purely offline.
    (home / "models_dev_cache.json").write_text(
        json.dumps(
            {
                "openrouter": {
                    "name": "OpenRouter",
                    "env": ["OPENROUTER_API_KEY"],
                    "models": {
                        "openai/gpt-4o": {
                            "id": "openai/gpt-4o",
                            "tool_call": True,
                            "reasoning": False,
                            "release_date": "2025-05-01",
                            "limit": {"context": 128000, "output": 16384},
                        }
                    },
                },
                "openai": {
                    "name": "OpenAI",
                    "env": ["OPENAI_API_KEY"],
                    "models": {
                        "gpt-4o": {
                            "id": "gpt-4o",
                            "tool_call": True,
                            "reasoning": False,
                            "release_date": "2025-05-01",
                            "limit": {"context": 128000, "output": 16384},
                        }
                    },
                },
                "anthropic": {
                    "name": "Anthropic",
                    "env": ["ANTHROPIC_API_KEY"],
                    "models": {
                        "claude-sonnet-4-5": {
                            "id": "claude-sonnet-4-5",
                            "tool_call": True,
                            "reasoning": True,
                            "release_date": "2025-09-01",
                            "limit": {"context": 200000, "output": 8192},
                        }
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    from hermes_cli import config as cfg_mod

    cfg_mod._LOAD_CONFIG_CACHE.clear()
    cfg_mod._RAW_CONFIG_CACHE.clear()
    cfg_mod.invalidate_env_cache()
    return home


def _count_calls(monkeypatch, targets: list[tuple[object, str, str]]) -> dict[str, int]:
    counts: dict[str, int] = {label: 0 for _, _, label in targets}
    for obj, attr, label in targets:
        orig = getattr(obj, attr)

        @functools.wraps(orig)
        def wrapped(*args, _orig=orig, _label=label, **kwargs):
            counts[_label] += 1
            return _orig(*args, **kwargs)

        monkeypatch.setattr(obj, attr, wrapped)
    return counts


def test_build_model_options_payload_memo_call_counts(memo_env, monkeypatch):
    """(a) Uncached executions of the memoized targets stay bounded within one build."""
    import providers
    from agent.credential_pool import seeding
    from hermes_cli import auth
    import hermes_cli.secret_snapshot as ss

    # Ensure provider discovery has completed so we measure steady-state build calls.
    providers.list_providers()

    targets = [
        (providers, "_list_providers_uncached", "list_providers"),
        (providers, "_home_layer_uncached", "_home_layer"),
        (seeding, "_load_pool_uncached", "load_pool"),
        (ss, "prefer_profile_value", "get_env_value_prefer_dotenv"),
        (ss, "current_profile_secret_snapshot", "secret_snapshot"),
        (auth, "read_store_text", "_load_auth_store"),
        (providers, "list_providers", "outer_list_providers"),
        (providers, "_home_layer", "outer_home_layer"),
        (auth, "_load_auth_store", "outer_load_auth_store"),
        (seeding, "get_env_prefer_dotenv", "outer_get_env_prefer_dotenv"),
    ]
    counts = _count_calls(monkeypatch, targets)

    ctx = load_picker_context()
    with patch("hermes_cli.inventory._prewarm_pricing_async", return_value=None):
        payload = build_model_options_payload(ctx)

    assert len(payload["providers"]) >= 3
    # 実測 1 回 → 上限 2（理由: 初回ビルドで1回のみ解決し、2回目以降や54回の呼び出しはメモヒットする; 余裕+1）
    assert counts["list_providers"] <= 2, counts
    # 実測 1 回 → 上限 2（理由: 1159回の探索・レジストリ参照に対し、build中はstamp確認を1回に固定）
    assert counts["_home_layer"] <= 2, counts
    # 実測 4 回 → 上限 6（理由: 初回読み出し1回 + 環境変数シード永続化に伴う無効化後の再読込数回のみ; 175回→4回）
    assert counts["_load_auth_store"] <= 6, counts
    # 実測 1 回 → 上限 2（理由: プロファイル全体の .env スナップショット構築をbuild中1回に集約）
    assert counts["secret_snapshot"] <= 2, counts
    # 実測 52 回 → 上限 60（理由: 各ユニークslugにつき1回のみ; 同一slugの重複ロード89+回を排除）
    assert counts["load_pool"] <= 60, counts
    # 実測 134 回 → 上限 145（理由: 異なる環境変数名ごとに最大1回; secret_snapshot共有かつ重複キー再読込なし）
    assert counts["get_env_value_prefer_dotenv"] <= 145, counts
    assert counts["get_env_value_prefer_dotenv"] < counts["outer_get_env_prefer_dotenv"], counts


def test_build_model_options_payload_parity_with_and_without_memo(memo_env):
    """(b) Memo-scoped build_model_options_payload matches the unscoped output identically."""
    ctx = load_picker_context()

    with (
        patch("hermes_cli.inventory._prewarm_pricing_async", return_value=None),
        patch("hermes_cli.inventory.build_memo_scope", contextlib.nullcontext),
    ):
        unscoped = build_model_options_payload(ctx)

    with patch("hermes_cli.inventory._prewarm_pricing_async", return_value=None):
        scoped = build_model_options_payload(ctx)

    assert json.dumps(scoped, sort_keys=True) == json.dumps(unscoped, sort_keys=True)
    assert [r["slug"] for r in scoped["providers"]] == [r["slug"] for r in unscoped["providers"]]
    assert len(scoped["providers"]) == len(unscoped["providers"])


def test_unscoped_calls_are_not_memoized_and_expired_context_never_reuses_memo(memo_env, monkeypatch):
    """(c) Outside a scope there is no memoization; copied contexts see expiration."""
    import providers
    from agent.credential_pool import seeding
    from hermes_cli import auth
    import hermes_cli.config as cfg
    import hermes_cli.secret_snapshot as ss

    providers.list_providers()

    targets = [
        (providers, "_list_providers_uncached", "list_providers"),
        (providers, "_home_layer_uncached", "_home_layer"),
        (seeding, "_load_pool_uncached", "load_pool"),
        (ss, "prefer_profile_value", "get_env_value_prefer_dotenv"),
        (auth, "read_store_text", "_load_auth_store"),
    ]
    counts = _count_calls(monkeypatch, targets)

    assert current_build_memo() is None
    for _ in range(2):
        providers.list_providers()
        providers._home_layer()
        seeding.load_pool("openrouter")
        cfg.get_env_value_prefer_dotenv("OPENROUTER_API_KEY")
        auth._load_auth_store()

    assert counts["list_providers"] == 2
    # list_providers() also calls _home_layer(), so 2 * 2 = 4 uncached calls outside scope.
    assert counts["_home_layer"] == 4
    assert counts["load_pool"] == 2
    assert counts["get_env_value_prefer_dotenv"] >= 2
    assert counts["_load_auth_store"] >= 2

    # Capture a context inside an active scope (simulating _prewarm_pricing_async).
    with build_memo_scope() as active_memo:
        assert auth._load_auth_store()["active_provider"] == "openrouter"
        assert cfg.get_env_value_prefer_dotenv("OPENROUTER_API_KEY") == "sk-or-test-111111"
        assert seeding.load_pool("openrouter").has_credentials()
        copied_ctx = copy_context()
        assert active_memo.is_active()

    assert not active_memo.is_active()
    assert current_build_memo() is None

    # Mutate disk state after the scope expired.
    store = auth._load_auth_store()
    store["active_provider"] = "anthropic"
    auth._save_auth_store(store)
    cfg.save_env_value("OPENROUTER_API_KEY", "sk-or-rotated-999999")

    before_counts = dict(counts)
    worker_results: dict[str, object] = {}

    def _background_worker() -> None:
        worker_results["memo"] = current_build_memo()
        worker_results["active_provider"] = auth._load_auth_store().get("active_provider")
        worker_results["env_val"] = cfg.get_env_value_prefer_dotenv("OPENROUTER_API_KEY")
        worker_results["pool_entries"] = seeding.load_pool("openrouter").entries()
        worker_results["providers"] = providers.list_providers()

    thread = threading.Thread(target=copied_ctx.run, args=(_background_worker,))
    thread.start()
    thread.join(timeout=10)
    assert not thread.is_alive()

    assert worker_results["memo"] is None
    assert worker_results["active_provider"] == "anthropic"
    assert worker_results["env_val"] == "sk-or-rotated-999999"
    assert worker_results["pool_entries"][0].access_token == "sk-or-rotated-999999"
    assert counts["list_providers"] == before_counts["list_providers"] + 1
    assert counts["_load_auth_store"] > before_counts["_load_auth_store"]
    assert counts["load_pool"] == before_counts["load_pool"] + 1


def test_reentrant_scope_force_bypass_exceptions_and_threads(memo_env, monkeypatch):
    """Nested scopes stay open until the outermost exits; force_stamp_check bypasses;
    exceptions are not cached; concurrent threads sharing a scope remain consistent."""
    import providers
    from hermes_cli import auth

    providers.list_providers()

    with build_memo_scope() as outer:
        with build_memo_scope() as inner:
            assert inner is outer
            assert current_build_memo() is outer
        assert current_build_memo() is outer
        assert outer.is_active()
    assert not outer.is_active()

    # force_stamp_check=True bypasses _home_layer memo.
    home_calls = 0
    orig_home_uncached = providers._home_layer_uncached

    def counted_home(*, force_stamp_check: bool = False):
        nonlocal home_calls
        home_calls += 1
        return orig_home_uncached(force_stamp_check=force_stamp_check)

    monkeypatch.setattr(providers, "_home_layer_uncached", counted_home)
    with build_memo_scope():
        providers._home_layer()
        providers._home_layer()
        assert home_calls == 1
        providers._home_layer(force_stamp_check=True)
        assert home_calls == 2
        # Bypass invalidated the layer memo, so the next normal call refreshes once.
        providers._home_layer()
        assert home_calls == 3

    # Exceptions must never be cached.
    attempts = 0
    orig_read_store_text = auth.read_store_text

    def flaky_read(path):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("transient read failure")
        return orig_read_store_text(path)

    monkeypatch.setattr(auth, "read_store_text", flaky_read)
    with build_memo_scope():
        with pytest.raises(OSError, match="transient read failure"):
            auth._load_auth_store()
        store = auth._load_auth_store()
        assert store["active_provider"] == "openrouter"
        assert attempts == 2

    # Concurrent threads reading inside the same active build scope do not fail or race.
    errors: list[BaseException] = []
    with build_memo_scope():
        ctx1 = copy_context()
        ctx2 = copy_context()

        def reader():
            try:
                for _ in range(10):
                    assert auth._load_auth_store()["active_provider"] == "openrouter"
                    assert len(providers.list_providers()) > 0
            except BaseException as exc:  # pragma: no cover - test assertion
                errors.append(exc)

        t1 = threading.Thread(target=ctx1.run, args=(reader,))
        t2 = threading.Thread(target=ctx2.run, args=(reader,))
        t1.start()
        t2.start()
        t1.join(timeout=10)
        t2.join(timeout=10)
    assert errors == []


def test_in_scope_auth_save_invalidates_memo_and_copies_protect_mutations(memo_env):
    """(d) Saving auth_store inside a build scope invalidates auth_store and pool memos;
    caller mutations to returned dicts/lists/pools do not corrupt the memo."""
    import providers
    from agent.credential_pool import seeding
    from hermes_cli import auth

    with build_memo_scope():
        store1 = auth._load_auth_store()
        assert store1["active_provider"] == "openrouter"
        # Mutate returned dict in place; memoized snapshot must remain clean.
        store1["active_provider"] = "corrupted-in-memory"
        assert auth._load_auth_store()["active_provider"] == "openrouter"

        provs1 = providers.list_providers()
        provs1.clear()
        assert len(providers.list_providers()) > 0

        pool1 = seeding.load_pool("openrouter")
        pool1._entries.clear()
        assert seeding.load_pool("openrouter").has_credentials()

        # Persist a real change via _save_auth_store -> next reads must see new values.
        updated = auth._load_auth_store()
        updated["active_provider"] = "openai-api"
        updated["credential_pool"]["custom:test"] = [
            {
                "id": "ct1",
                "label": "custom-key",
                "auth_type": "api_key",
                "priority": 0,
                "source": "manual",
                "access_token": "sk-custom-v2",
            }
        ]
        auth._save_auth_store(updated)

        assert auth._load_auth_store()["active_provider"] == "openai-api"
        custom_pool = seeding.load_pool("custom:test")
        assert [e.access_token for e in custom_pool.entries()] == ["sk-custom-v2"]
