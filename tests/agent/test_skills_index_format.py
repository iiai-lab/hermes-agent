"""Shape of the <available_skills> index rows (single-skill categories, headers, clipped descriptions)."""
import contextlib
import importlib
import re
import sys
from types import ModuleType

import pytest

from agent.prompt_builder import build_skills_system_prompt, clear_skills_system_prompt_cache
from agent.skill_utils import SKILL_PROMPT_DESC_LIMIT, clip_skill_description, get_index_excluded_skill_names
from agent.skills_index_delta import index_entries
from tools.skills_tool import skill_view

LONG = "Use when cutting, publishing, or abandoning a hermes-agent release and its notes."


@pytest.fixture(autouse=True)
def _fresh_cache():
    clear_skills_system_prompt_cache(clear_snapshot=True)
    yield
    clear_skills_system_prompt_cache(clear_snapshot=True)


def _skill(root, rel, desc):
    d = root / rel
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(f"---\nname: {d.name}\ndescription: {desc}\n---\n\nBody.\n", encoding="utf-8")


def test_index_rows_carry_each_name_once_and_never_a_half_word(monkeypatch, tmp_path):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skills = tmp_path / "skills"
    _skill(skills, "creative/ascii-art", "ASCII art banners.")
    _skill(skills, "creative/pixel-art", "Pixel art sprites.")
    (skills / "creative" / "DESCRIPTION.md").write_text(
        "---\ndescription: Creative content generation and visual design tools.\n---\n", encoding="utf-8")
    _skill(skills, "computer-use", "Drive the desktop.")  # a top-level skill is its own category
    _skill(skills, "github/hermes-release", LONG)

    prompt = build_skills_system_prompt()
    block = re.search(r"<available_skills>\n(.*?)\n</available_skills>", prompt, re.DOTALL).group(1)
    lines = block.splitlines()

    assert "  creative:" in lines and "Creative content generation" not in block
    assert "  - computer-use: Drive the desktop." in lines and "  computer-use:" not in lines
    release = next(line for line in lines if "hermes-release" in line)
    assert release.startswith("  - hermes-release: ")
    shown = release.split(": ", 1)[1]
    assert len(shown) <= SKILL_PROMPT_DESC_LIMIT and shown.endswith("...")
    kept = shown[:-3]
    assert LONG.startswith(kept) and LONG[len(kept)] in " ,"  # cut lands between words
    # The turn-delta parser reads flattened rows like nested ones.
    assert set(index_entries(prompt)) == {"ascii-art", "pixel-art", "computer-use", "hermes-release"}


@pytest.mark.parametrize("sep", ["\t", "\u00a0"], ids=["tab", "nbsp"])
def test_clip_cuts_at_any_whitespace_never_inside_a_word(sep):
    desc = f"alpha{sep}" + f"bravo{sep}" * 12
    shown = clip_skill_description(desc)
    assert len(shown) <= SKILL_PROMPT_DESC_LIMIT and shown.endswith("...")
    assert set(shown[:-3].split(sep)) == {"alpha", "bravo"}  # whole words only, no "bra..."



def test_index_desc_limit_widens_the_index_and_rebuilds_a_stale_snapshot(monkeypatch, tmp_path):
    """skills.index_desc_limit shows the full description; flipping it back clips again even though
    no SKILL.md changed (the on-disk snapshot and LRU must not serve rows clipped at the old width)."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    _skill(tmp_path / "skills", "github/hermes-release", LONG)
    config = tmp_path / "config.yaml"

    def release_row(fresh_process: bool):
        if fresh_process:  # drop only the in-process LRU; the disk snapshot stays
            clear_skills_system_prompt_cache()
        return index_entries(build_skills_system_prompt())["hermes-release"]

    assert release_row(fresh_process=False).endswith("...")
    config.write_text("skills:\n  index_desc_limit: 200\n", encoding="utf-8")
    assert release_row(fresh_process=False) == f"  - hermes-release: {LONG}"  # LRU must not serve the old width
    config.write_text("skills:\n  index_desc_limit: 5\n", encoding="utf-8")  # below the floor: 60
    assert release_row(fresh_process=True).endswith("...")  # nor the disk snapshot
    config.write_text("skills:\n  index_desc_limit: \"\u00b2\"\n", encoding="utf-8")  # isdigit() but not int()
    assert release_row(fresh_process=True).endswith("...")


def test_index_exclude_omits_only_the_named_copy_and_skill_view_still_loads_it(monkeypatch, tmp_path):
    """skills.index_exclude drops a copy from the prompt index by name or by root-relative path —
    the path form keeps the formal skill whose name a backup copy shares — while skill_view still
    loads the omitted copy by its exact path. The essential skill can never be excluded."""
    import json

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skills = tmp_path / "skills"
    _skill(skills, "devops/docker-ops", "Run containers.")
    _skill(skills, "devops/dated-ops-2026-01-01", "Old dated copy.")
    _skill(skills, "autonomous-ai-agents/orca-chat-conductor", "Formal conductor.")
    _skill(skills, "autonomous-ai-agents/orca-chat-conductor/backup-20261212-offload-routing", "Backup copy.")
    _skill(skills, "hermes-agent", "Operating manual.")
    _skill(skills, "autonomous-ai-agents/hermes-agent", "Bundled operating manual.")  # same declared name
    config = tmp_path / "config.yaml"

    def build():
        clear_skills_system_prompt_cache()
        return build_skills_system_prompt()

    def entries():
        return set(index_entries(build()))

    # Off: the formal copy wins its bare name in the index; the backup copy nested inside it is
    # not listed at all (support-dir pruning hides skill trees under another skill root), though
    # skill_view still loads it by exact path (asserted below).
    assert {"docker-ops", "dated-ops-2026-01-01", "orca-chat-conductor"} <= entries()
    assert "autonomous-ai-agents/orca-chat-conductor/backup-20261212-offload-routing" not in entries()

    config.write_text("skills:\n  index_exclude:\n    - dated-ops-2026-01-01\n"
                      "    - autonomous-ai-agents/orca-chat-conductor/backup-20261212-offload-routing\n"
                      "    - hermes-agent\n"
                      "    - autonomous-ai-agents/hermes-agent\n", encoding="utf-8")
    clear_skills_system_prompt_cache()  # snapshot-safe build; cache-key flip asserted in the group test
    shown = entries()
    assert "dated-ops-2026-01-01" not in shown
    assert "autonomous-ai-agents/orca-chat-conductor/backup-20261212-offload-routing" not in shown
    assert "orca-chat-conductor" in shown and "docker-ops" in shown
    # Essential: with two copies sharing the declared name, the catalog lists only the path form —
    # both copies stay listed (neither is excluded), asserted just below.
    assert "skills.index_exclude (2)" in build()  # footnote counts the dated copy and the backup copy

    viewed = json.loads(skill_view("devops/dated-ops-2026-01-01"))
    assert viewed["success"] is True and viewed["name"] == "dated-ops-2026-01-01"
    excluded_names = get_index_excluded_skill_names()
    assert "dated-ops-2026-01-01" in excluded_names
    assert "hermes-agent" not in excluded_names  # essential name refused at the getter
    # ...and the path form cannot slip past it either: both copies stay listed by path.
    assert "autonomous-ai-agents/hermes-agent" in shown
    assert "hermes-agent" in shown or "autonomous-ai-agents/hermes-agent" in shown
    # The backup copy nested under the formal skill's tree is path-loadable too.
    nested = json.loads(skill_view("autonomous-ai-agents/orca-chat-conductor/backup-20261212-offload-routing"))
    assert nested["success"] is True and "backup-20261212-offload-routing" in nested["path"]


def test_group_descriptions_compact_index_and_cache_key(monkeypatch, tmp_path):
    """skills.index_group_descriptions: a category with DESCRIPTION.md shows the clipped group
    text with names only, a 10+ same-prefix group writes the prefix once, other multi-skill
    categories list names only, and a one-skill category keeps its detailed row. The delta parser
    expands folded rows back to full load names, and flipping the config must not serve a stale
    cached index."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skills = tmp_path / "skills"
    _skill(skills, "creative/ascii-art", "ASCII art banners.")
    _skill(skills, "creative/pixel-art", "Pixel art sprites.")
    (skills / "creative" / "DESCRIPTION.md").write_text(
        "---\ndescription: Creative content generation and visual design tools for every surface and more.\n---\n",
        encoding="utf-8")
    for i in range(12):
        _skill(skills, f"shared-agent-memory/agentmemory-topic-{i:02d}", f"Topic {i} notes.")
    _skill(skills, "shared-agent-memory/lone-wolf", "Standalone skill.")
    _skill(skills, "devops/docker-ops", "Run containers.")
    _skill(skills, "devops/terraform-ops", "Plan infra.")
    _skill(skills, "computer-use", "Drive the desktop.")
    # One-skill category that DOES have a DESCRIPTION.md: must keep its single detailed row.
    _skill(skills, "note-taking/obsidian", "Save notes in Obsidian.")
    (skills / "note-taking" / "DESCRIPTION.md").write_text(
        "Note taking skills, to save information and assist with knowledge work.\n", encoding="utf-8")
    config = tmp_path / "config.yaml"

    classic = build_skills_system_prompt()
    assert "Creative content generation" not in classic
    assert "- agentmemory-topic-00: Topic 0 notes." in classic

    config.write_text("skills:\n  index_group_descriptions: true\n", encoding="utf-8")
    compact = build_skills_system_prompt()  # no manual cache clear: the key must have moved
    assert "compact" not in classic
    block = re.search(r"<available_skills>\n(.*?)\n</available_skills>", compact, re.DOTALL).group(1)
    lines = block.splitlines()
    described = next(l for l in lines if l.startswith("  creative — "))
    assert described.startswith("  creative — Creative content generation and visual design... ")
    assert "ascii-art" in described and "pixel-art" in described and "- ascii-art:" not in block
    folded = next(l for l in lines if "[agentmemory-… names only" in l)
    assert folded.count("agentmemory-") == 2  # prefix written once, plus the load instruction
    assert "topic-00" in folded and "agentmemory-topic-00" not in folded
    assert "  devops [names only]: docker-ops, terraform-ops" in lines
    assert "  - computer-use: Drive the desktop." in lines  # one-skill category keeps its row
    assert "  - obsidian: Save notes in Obsidian." in lines  # ...even when the category has a DESCRIPTION.md
    assert not any(l.startswith("  note-taking —") for l in lines)
    assert "omit per-skill descriptions in this compact index" in compact  # footnote names the form

    entries = index_entries(compact)
    assert {"ascii-art", "pixel-art", "docker-ops", "terraform-ops", "computer-use", "lone-wolf",
            "obsidian"} <= set(entries)
    assert {f"agentmemory-topic-{i:02d}" for i in range(12)} <= set(entries)

    config.write_text("skills:\n  index_group_descriptions: false\n", encoding="utf-8")
    restored = build_skills_system_prompt()
    assert restored == classic  # removing the setting restores the classic index byte for byte


def test_disabled_exclude_and_groups_compose_on_an_agentmemory_heavy_tree(monkeypatch, tmp_path):
    """The shape a long-lived agent home has: mostly skills.disabled, a handful of dated
    agentmemory-* copies kept out of the index via skills.index_exclude, and the compact index on.
    The three settings must compose — a disabled skill stays unlisted AND unloadable (and is never
    counted in the exclude footnote), an excluded skill stays loadable, every other skill is still
    reachable from the compact index, and the section shrinks well below the classic one."""
    import json

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    skills = tmp_path / "skills"
    desc = "Use when handling this topic; long description text here."  # < the 60-char index clip
    for i in range(14):
        _skill(skills, f"shared-agent-memory/agentmemory-topic-{i:02d}", desc)
    dated = [f"agentmemory-review-checklist-2026-11-0{n}" for n in (1, 2, 3)]
    for name in dated:
        _skill(skills, f"shared-agent-memory/{name}", desc)
    _skill(skills, "shared-agent-memory/agentmemory-old-2026-01-01", desc)  # disabled AND excluded
    for letter in "abcdef":
        _skill(skills, f"devops/ops-{letter}", desc)
    config = tmp_path / "config.yaml"
    disabled_only = "skills:\n  disabled:\n    - agentmemory-old-2026-01-01\n    - ops-f\n"

    config.write_text(disabled_only, encoding="utf-8")
    classic = build_skills_system_prompt()
    listed_classic = set(index_entries(classic))
    assert not {"agentmemory-old-2026-01-01", "ops-f"} & listed_classic
    assert set(dated) <= listed_classic and "ops-a" in listed_classic

    config.write_text(
        disabled_only
        + "  index_group_descriptions: true\n  index_exclude:\n"
        + "".join(f"    - {name}\n" for name in [*dated, "agentmemory-old-2026-01-01"]),
        encoding="utf-8")
    compact = build_skills_system_prompt()  # no manual cache clear: the key must have moved
    listed_compact = set(index_entries(compact))

    assert listed_classic - listed_compact == set(dated)  # only the dated copies leave the index
    assert listed_compact - listed_classic == set()
    assert "skills.index_exclude (3)" in compact  # the already-disabled name is not counted twice
    assert desc in classic  # the classic index prints each description whole (it is under the clip)
    assert desc not in compact  # ...and the compact index prints none of them
    assert len(compact) < len(classic) - (15 * len(desc)) // 2  # shrinks by about half the 15 descriptions

    for name in sorted(listed_compact):  # everything the compact index lists still loads by name
        assert json.loads(skill_view(name))["success"] is True, name
    for name in dated:  # index-only omission: excluded skills stay loadable
        assert json.loads(skill_view(name))["success"] is True, name
    for name in ("agentmemory-old-2026-01-01", "ops-f"):  # skills.disabled still wins
        assert json.loads(skill_view(name))["success"] is False, name


@contextlib.contextmanager
def _without_modules(*names: str):
    saved = []
    for name in names:
        parent_name, _, attr = name.rpartition(".")
        parent = sys.modules.get(parent_name) if parent_name else None
        had_attr = parent is not None and hasattr(parent, attr)
        saved_attr = getattr(parent, attr, None) if had_attr else None
        saved_mod = sys.modules.pop(name, None)
        if had_attr:
            delattr(parent, attr)
        saved.append((name, saved_mod, parent, attr, had_attr, saved_attr))
    try:
        yield
    finally:
        for name, saved_mod, parent, attr, had_attr, saved_attr in reversed(saved):
            if saved_mod is not None:
                sys.modules[name] = saved_mod
            else:
                sys.modules.pop(name, None)
            if parent is not None:
                if had_attr:
                    setattr(parent, attr, saved_attr)
                elif hasattr(parent, attr):
                    delattr(parent, attr)


@pytest.mark.parametrize("mod_name", ["agent.curator", "agent.learn_prompt", "tools.skill_linter"])
def test_lazy_skill_consumers_load_and_run_against_n1_skill_utils(monkeypatch, mod_name):
    import agent
    import agent.skill_utils as real_skill_utils

    legacy_utils = ModuleType("agent.skill_utils")
    for attr, val in vars(real_skill_utils).items():
        if attr != "get_skill_desc_limit":
            setattr(legacy_utils, attr, val)
    monkeypatch.setitem(sys.modules, "agent.skill_utils", legacy_utils)
    monkeypatch.setattr(agent, "skill_utils", legacy_utils, raising=False)

    with _without_modules(mod_name):
        mod = importlib.import_module(mod_name)
        if mod_name == "agent.curator":
            assert mod.get_skill_desc_limit() == SKILL_PROMPT_DESC_LIMIT
        elif mod_name == "agent.learn_prompt":
            prompt = mod.build_learn_prompt("summarize api")
            assert f"<={SKILL_PROMPT_DESC_LIMIT} characters" in prompt
            assert "summarize api" in prompt
        else:
            findings = mod.lint_content(
                f"---\nname: long-desc\ndescription: {'x' * (SKILL_PROMPT_DESC_LIMIT + 10)}\n---\n\n# Body\n",
            )
            desc_findings = [f for f in findings if f.rule == "description-length"]
            assert desc_findings and str(SKILL_PROMPT_DESC_LIMIT) in desc_findings[0].message


@pytest.mark.parametrize("mod_name", ["agent.curator", "agent.learn_prompt", "tools.skill_linter"])
def test_lazy_skill_consumers_do_not_swallow_missing_skill_utils(monkeypatch, mod_name):
    monkeypatch.setitem(sys.modules, "agent.skill_utils", None)
    with _without_modules(mod_name), pytest.raises(ModuleNotFoundError):
        importlib.import_module(mod_name)
