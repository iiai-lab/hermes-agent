"""``plugins.install_in_every_profile``: plugins the owner names in the default home's config join the
default-plugin set whatever their catalog tier, so every existing profile and every profile created later
gets them through the one installer that already serves ``default: true`` entries.

Real config.yaml files under a temp default home; the catalog is a stand-in list of parsed entries.
"""

from __future__ import annotations

import pytest

from hermes_cli import default_plugins
from hermes_cli import plugin_catalog
from hermes_cli.plugin_catalog import entry_from_mapping


def _entry(name: str, tier: str, default: bool = False):
    return entry_from_mapping({"name": name, "repo": "https://github.com/example/" + name, "sha": "b" * 40,
                               "description": "d", "maintainer": "m", "tier": tier, "default": default}, name)


@pytest.fixture
def default_home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(plugin_catalog, "load_catalog_live", lambda: [
        _entry("cursor-provider", "community"),
        _entry("claude-subscription-directsdk", "official"),
        _entry("accent-picker", "official", default=True),
        _entry("other-community", "community"),
    ])
    return home


def _names() -> list[str]:
    return sorted(entry.name for entry in default_plugins.default_entries())


def test_without_the_key_only_catalog_defaults_are_installed_everywhere(default_home):
    assert _names() == ["accent-picker"]


def test_a_named_plugin_joins_the_defaults_whatever_its_tier(default_home):
    (default_home / "config.yaml").write_text(
        "plugins:\n  install_in_every_profile:\n    - cursor-provider\n    - claude-subscription-directsdk\n",
        encoding="utf-8")

    assert _names() == ["accent-picker", "claude-subscription-directsdk", "cursor-provider"]


def test_an_unnamed_community_plugin_stays_out(default_home):
    (default_home / "config.yaml").write_text(
        "plugins:\n  install_in_every_profile: [cursor-provider]\n", encoding="utf-8")

    assert "other-community" not in _names()


@pytest.mark.parametrize("value", ["cursor-provider", {"cursor-provider": True}, 5, None])
def test_a_malformed_value_names_nothing(default_home, value):
    import json
    (default_home / "config.yaml").write_text(
        json.dumps({"plugins": {"install_in_every_profile": value}}), encoding="utf-8")

    assert _names() == ["accent-picker"]
