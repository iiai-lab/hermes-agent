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


def _write_list(home, *names: str) -> None:
    import json
    home.mkdir(parents=True, exist_ok=True)
    (home / "config.yaml").write_text(
        json.dumps({"plugins": {"install_in_every_profile": list(names)}}), encoding="utf-8")


def test_a_profile_launched_process_reads_only_the_default_homes_list(default_home, monkeypatch):
    profile = default_home / "profiles" / "bot1"
    _write_list(default_home, "cursor-provider")
    _write_list(profile, "claude-subscription-directsdk")  # the profile's own list is not the owner's
    monkeypatch.setenv("HERMES_HOME", str(profile))

    assert _names() == ["accent-picker", "cursor-provider"]


def test_a_scope_bound_profile_reads_its_roots_default_home_not_the_launch_home(default_home, tmp_path, monkeypatch):
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    other_root = tmp_path / "other"
    profile = other_root / "profiles" / "botx"
    _write_list(default_home, "other-community")  # the launch home's list must not leak across roots
    _write_list(other_root, "cursor-provider")
    _write_list(profile, "claude-subscription-directsdk")

    token = set_hermes_home_override(profile)
    try:
        assert _names() == ["accent-picker", "cursor-provider"]
    finally:
        reset_hermes_home_override(token)


def test_a_broken_config_names_nothing(default_home):
    (default_home / "config.yaml").write_text("plugins: [unclosed\n  install_in_every_profile: {\n",
                                              encoding="utf-8")

    assert _names() == ["accent-picker"]


def test_a_list_element_that_is_not_a_name_is_ignored(default_home):
    _write_list(default_home, "cursor-provider", None, 7, {"a": 1}, "  ", " claude-subscription-directsdk ")

    assert _names() == ["accent-picker", "claude-subscription-directsdk", "cursor-provider"]


def test_a_name_the_catalog_lacks_installs_nothing(default_home):
    _write_list(default_home, "no-such-plugin")

    assert _names() == ["accent-picker"]


def test_a_named_plugin_this_os_cannot_run_is_not_installed(default_home, monkeypatch):
    from hermes_platform.host.facts import os_family
    elsewhere = next(p for p in ("linux", "macos", "windows") if p != os_family())
    base = plugin_catalog.load_catalog_live()
    monkeypatch.setattr(plugin_catalog, "load_catalog_live", lambda: [
        *base,
        entry_from_mapping({"name": "elsewhere-only", "repo": "https://github.com/example/e", "sha": "c" * 40,
                            "description": "d", "maintainer": "m", "tier": "community",
                            "platforms": [elsewhere]}, "elsewhere-only"),
    ])
    _write_list(default_home, "elsewhere-only", "cursor-provider")

    assert _names() == ["accent-picker", "cursor-provider"]


@pytest.mark.parametrize("text", ["- a\n- b\n", "hello\n", "42\n"])
def test_a_config_that_is_valid_yaml_but_not_a_mapping_names_nothing(default_home, text):
    (default_home / "config.yaml").write_text(text, encoding="utf-8")

    assert _names() == ["accent-picker"]
