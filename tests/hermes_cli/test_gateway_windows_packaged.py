"""Packaged (Store/MSIX) installs resolve the payload at launch.

A Store update replaces the versioned package folder, so a launcher that
bakes the versioned path breaks sign-in auto-start until the next repair.
Packaged launchers resolve the current InstallLocation with Get-AppxPackage
when they run (package name only, no version), launch the execution alias
under ``%LOCALAPPDATA%\\Microsoft\\WindowsApps\\<family>`` (no version in the
family name, so it cannot rot with an update), and end quietly when the
payload or the alias is gone. An ordinary install renders the same bytes
as before.
"""
import pytest

from hermes_cli import gateway_windows

pytestmark = pytest.mark.platforms("any")

_FULL_NAME = "NousResearch.HermesAgent_2026.7946.8261.0_x64__abc123def456"
_NAME = _FULL_NAME.split("_")[0]
_PUBLISHER_ID = _FULL_NAME.split("_")[4]
_FAMILY = f"{_NAME}_{_PUBLISHER_ID}"
_VERSION = "2026.7946"
_PACKAGED_PYTHON = rf"C:\Program Files\WindowsApps\{_FULL_NAME}\app\resources\agent-payload\tools\Scripts\python.exe"
_HOME = r"C:\Users\Sam\AppData\Local\hermes"
_LOCAL_APPDATA = r"C:\Users\Sam\AppData\Local"
_ALIAS = rf"{_LOCAL_APPDATA}\Microsoft\WindowsApps\{_FAMILY}\hermes.exe"
_ORDINARY_PYTHON = r"C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe"

# Base render (fork main 004f68c753, before any packaged handling) for the
# ordinary install below: working via the venv python, home passed straight
# through. Keep the two in sync when the ordinary render legitimately changes.
_ORDINARY_EXPECTED = (
    "@echo off\r\n"
    "rem Hermes Agent Gateway - Messaging Platform Integration\r\n"
    "cd /d C:\\Users\\Sam\\AppData\\Local\\hermes\r\n"
    # (kept byte-for-byte with the base render; see _ORDINARY_PYTHON)
    'set "HERMES_HOME=C:\\Users\\Sam\\AppData\\Local\\hermes"\r\n'
    'set "PYTHONIOENCODING=utf-8"\r\n'
    'set "HERMES_GATEWAY_DETACHED=1"\r\n'
    'set "VIRTUAL_ENV=C:\\Users\\Sam\\AppData\\Local\\hermes\\hermes-agent\\venv"\r\n'
    r"C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe"
    " -m hermes_cli.main gateway run --replace\r\n"
)


def _environ(monkeypatch):
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setenv("ProgramW6432", r"C:\Program Files")
    monkeypatch.setenv("LOCALAPPDATA", _LOCAL_APPDATA)


def _packaged_cmd(monkeypatch, python_path=_PACKAGED_PYTHON):
    _environ(monkeypatch)
    return gateway_windows._build_gateway_cmd_script(python_path, _HOME, _HOME, "")


def test_packaged_launcher_resolves_its_payload_at_launch(monkeypatch):
    cmd = _packaged_cmd(monkeypatch)
    assert _VERSION not in cmd
    assert _FULL_NAME not in cmd
    assert _NAME in cmd
    assert "Get-AppxPackage" in cmd
    assert "InstallLocation" in cmd
    assert "APPX_LOC" in cmd
    assert r"agent-payload\tools" in cmd
    assert r"agent-payload\hermes-agent" in cmd
    assert "exit /b 0" in cmd


def test_packaged_launcher_launches_the_quoted_alias(monkeypatch):
    cmd = _packaged_cmd(monkeypatch)
    quoted_alias = f'"{_ALIAS}"'
    run_lines = [line for line in cmd.splitlines() if "gateway run" in line]
    assert any(line.startswith(quoted_alias) for line in run_lines)
    assert "gateway run --replace" in run_lines[-1]
    assert r"tools\Scripts\python.exe" not in cmd
    assert "%APPX_LOC%" not in run_lines[-1]


def test_packaged_launcher_quietly_exits_when_the_alias_is_missing(monkeypatch):
    cmd = _packaged_cmd(monkeypatch)
    quoted_alias = f'"{_ALIAS}"'
    guard = f"if not exist {quoted_alias} exit /b 0"
    assert guard in cmd
    lines = cmd.splitlines()
    guard_idx = lines.index(guard)
    run_idx = next(i for i, line in enumerate(lines) if "gateway run" in line)
    payload_idx = next(i for i, line in enumerate(lines) if "agent-payload\\tools" in line and "VIRTUAL_ENV" in line)
    assert payload_idx < guard_idx < run_idx


def test_packaged_launcher_never_uses_the_baked_versioned_paths(monkeypatch):
    cmd = _packaged_cmd(monkeypatch)
    assert _VERSION not in cmd
    assert "8261" not in cmd
    assert _FULL_NAME not in cmd
    assert _FAMILY in cmd
    assert _PUBLISHER_ID in cmd
    assert "WindowsApps" in cmd


def test_packaged_launcher_quotes_a_space_bearing_alias(monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\Sam Smith\AppData\Local")
    cmd = gateway_windows._build_gateway_cmd_script(
        _PACKAGED_PYTHON, _HOME, _HOME, ""
    )
    spaced_alias = rf"C:\Users\Sam Smith\AppData\Local\Microsoft\WindowsApps\{_FAMILY}\hermes.exe"
    assert f'"{spaced_alias}" gateway run' in cmd
    assert f'if not exist "{spaced_alias}" exit /b 0' in cmd


@pytest.mark.parametrize(
    "bad_name",
    [
        "NousResearch.HermesAgent;whoami",
        "NousResearch.HermesAgent$(whoami)",
        "NousResearch.HermesAgent|whoami",
        "NousResearch.HermesAgent whoami",
        "NousResearch.HermesAgent'whoami",
        'NousResearch.HermesAgent"whoami',
        "NousResearch.HermesAgent`whoami",
        "NousResearch.HermesAgent&whoami",
        "NousResearch.HermesAgent%whoami",
        "NousResearch.HermesAgent%LocalAppData%",
    ],
)
def test_shell_metacharacters_in_the_package_name_fall_back(monkeypatch, bad_name):
    full_name = "_".join([bad_name, "1.0.0.0", "x64", "", "abc123"])
    python_path = rf"C:\Program Files\WindowsApps\{full_name}\app\resources\agent-payload\tools\Scripts\python.exe"
    _environ(monkeypatch)
    cmd = gateway_windows._build_gateway_cmd_script(python_path, _HOME, _HOME, "")
    assert "Get-AppxPackage" not in cmd
    assert "APPX_LOC" not in cmd
    assert "gateway run" in cmd


def test_symbolic_package_name_never_reaches_the_powershell(monkeypatch):
    full_name = "NousResearch.HermesAgent|whoami_1.0.0.0_x64__abc123"
    python_path = rf"C:\Program Files\WindowsApps\{full_name}\app\resources\agent-payload\tools\Scripts\python.exe"
    _environ(monkeypatch)
    cmd = gateway_windows._build_gateway_cmd_script(python_path, _HOME, _HOME, "")
    assert "Get-AppxPackage" not in cmd
    assert "APPX_LOC" not in cmd
    assert "gateway run" in cmd


def test_ordinary_install_renders_the_same_bytes(monkeypatch):
    _environ(monkeypatch)
    cmd = gateway_windows._build_gateway_cmd_script(
        _ORDINARY_PYTHON, _HOME, _HOME, ""
    )
    assert cmd == _ORDINARY_EXPECTED


def test_failed_resolution_ends_quietly(monkeypatch):
    cmd = _packaged_cmd(monkeypatch)
    lines = cmd.splitlines()
    # The quiet exit comes before the payload is launched.
    resolve_idx = next(i for i, line in enumerate(lines) if "Get-AppxPackage" in line)
    exit_idx = next(i for i, line in enumerate(lines) if line.strip() == "exit /b 0")
    run_idx = next(i for i, line in enumerate(lines) if "gateway run" in line)
    assert resolve_idx < exit_idx < run_idx
