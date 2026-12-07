"""``plugins.install_in_every_profile`` on a home that already settled: the zero-parse fast path must notice
the owner's list changing, or the next start / ``ensure`` would answer "nothing pending" and the plugin
would wait for the catalog cache to expire (up to 6 hours) or for ``hermes update``."""

from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

import hermes_cli.plugin_catalog as pc
import pm.plugins_state
from hermes_cli import default_plugins
from hermes_cli.left_core_migration import migrate as lcm_migrate


class _FinishedChild:
    pid = 0

    def __init__(self, code: int) -> None:
        self.returncode = code

    def poll(self) -> int:
        return self.returncode


def _write_list(home: Path, *names: str) -> None:
    (home / "config.yaml").write_text(
        json.dumps({"plugins": {"install_in_every_profile": list(names)}}), encoding="utf-8")


@pytest.fixture
def settled(tmp_path, monkeypatch):
    """A home whose fresh catalog cache lists one community plugin (not a default), already settled."""
    home = tmp_path / "home"
    (home / "cache").mkdir(parents=True)
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(default_plugins, "_identity", lambda: "rev-owner-1")
    monkeypatch.setattr(pm.plugins_state, "dependency_homes", lambda: [home])
    monkeypatch.setattr(pc, "get_catalog_dir", lambda: tmp_path / "empty-in-tree")
    monkeypatch.setattr(pc, "_in_tree_catalog_time", None)
    (home / "cache" / "plugin-catalog.json").write_text(json.dumps({
        "generated_at": "2099-01-01T00:00:00+00:00",
        "entries": [{"name": "cursor-provider", "repo": "https://github.com/example/cursor-provider",
                     "sha": "b" * 40, "description": "d", "maintainer": "m", "tier": "community"}],
        "removed": []}), encoding="utf-8")
    monkeypatch.setattr(default_plugins, "_launch_ensure_child", lambda run_id, h: _FinishedChild(
        default_plugins._ensure_child_work(run_id, h, say=print)))
    calls: list[tuple[Path, str]] = []

    def install_into(h: Path, consent=None):
        def install(name: str, discard=None, on_step=None):
            calls.append((h, name))
            (h / "plugins" / name).mkdir(parents=True, exist_ok=True)
            return {"ok": True}
        return install

    monkeypatch.setattr(lcm_migrate, "_install_into", install_into)
    code, payload = default_plugins.ensure_defaults()
    assert code == 0 and payload["state"] == "nothing-pending"
    assert default_plugins._fast_settled_hit(home, [home]) is True
    return home, calls


def test_adding_the_list_after_settling_distributes_on_the_next_start(settled, monkeypatch):
    home, _ = settled
    spawned: list = []
    monkeypatch.setattr(default_plugins, "spawn_install", lambda h=None: spawned.append(h) or True)

    _write_list(home, "cursor-provider")

    assert default_plugins._fast_settled_hit(home, [home]) is False
    assert default_plugins.step_install_default_plugins() == {"ok": True, "spawned": True, "owed": True}
    assert len(spawned) == 1


def test_adding_the_list_after_settling_distributes_on_ensure(settled):
    home, calls = settled

    _write_list(home, "cursor-provider")
    code, payload = default_plugins.ensure_defaults()

    assert code == 0 and payload["state"] == "installed" and payload["installed"] == ["cursor-provider"]
    assert calls == [(home, "cursor-provider")]
    assert default_plugins._fast_settled_hit(home, [home]) is True  # and it is settled again


def test_a_name_the_catalog_lacks_settles_once_and_never_thrashes(settled):
    home, calls = settled

    _write_list(home, "no-such-plugin")
    default_plugins.ensure_defaults()  # one re-evaluation that finds nothing to install
    assert calls == []

    assert default_plugins._fast_settled_hit(home, [home]) is True
    code, payload = default_plugins.ensure_defaults()
    assert (code, payload["state"]) == (0, "nothing-pending") and calls == []


def test_removing_a_name_re_evaluates_once(settled):
    home, calls = settled
    _write_list(home, "cursor-provider")
    default_plugins.ensure_defaults()
    assert default_plugins._fast_settled_hit(home, [home]) is True

    _write_list(home)

    assert default_plugins._fast_settled_hit(home, [home]) is False
    default_plugins.ensure_defaults()
    assert default_plugins._fast_settled_hit(home, [home]) is True
    assert calls == [(home, "cursor-provider")]  # removing a name never uninstalls


def test_a_settled_marker_that_never_recorded_the_list_re_evaluates_once(settled):
    home, _ = settled
    marker = home / "cache" / "default-plugins.settled"
    record = json.loads(marker.read_text(encoding="utf-8"))
    record.pop("owner_named")  # the format before the list was recorded
    marker.write_text(json.dumps(record), encoding="utf-8")

    assert default_plugins._fast_settled_hit(home, [home]) is False
    default_plugins.ensure_defaults()
    assert default_plugins._fast_settled_hit(home, [home]) is True
