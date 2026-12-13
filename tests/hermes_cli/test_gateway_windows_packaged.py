"""Packaged (Store/MSIX) installs resolve the payload at launch.

A Store update replaces the versioned package folder, so a launcher that
bakes the versioned path breaks sign-in auto-start until the next repair.
Packaged launchers resolve the current InstallLocation with Get-AppxPackage
when they run (package name only, no version) and end quietly when the
payload is gone. An ordinary install renders the same bytes as before.
"""
import pytest

from hermes_cli import gateway_windows

pytestmark = pytest.mark.platforms("any")

_FULL_NAME = "NousResearch.HermesAgent_2026.7946.8261.0_x64__abc123def456"
_NAME = _FULL_NAME.split("_")[0]
_VERSION = "2026.7946"
_PACKAGED_PYTHON = rf"C:\Program Files\WindowsApps\{_FULL_NAME}\app\resources\agent-payload\tools\Scripts\python.exe"
_HOME = r"C:\Users\Sam\AppData\Local\hermes"
_ORDINARY_PYTHON = r"C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe"


def _environ(monkeypatch):
    monkeypatch.setenv("ProgramFiles", r"C:\Program Files")
    monkeypatch.setenv("ProgramW6432", r"C:\Program Files")
    monkeypatch.setenv("LOCALAPPDATA", r"C:\Users\Sam\AppData\Local")


def test_packaged_launcher_resolves_its_payload_at_launch(monkeypatch):
    _environ(monkeypatch)
    cmd = gateway_windows._build_gateway_cmd_script(
        _PACKAGED_PYTHON, _HOME, _HOME, ""
    )
    assert _VERSION not in cmd
    assert _FULL_NAME not in cmd
    assert _NAME in cmd
    assert "Get-AppxPackage" in cmd
    assert "InstallLocation" in cmd
    assert "APPX_LOC" in cmd
    assert r"agent-payload\tools" in cmd
    assert r"agent-payload\hermes-agent" in cmd
    assert "exit /b 0" in cmd


def test_ordinary_install_renders_the_same_bytes(monkeypatch):
    _environ(monkeypatch)
    cmd = gateway_windows._build_gateway_cmd_script(
        _ORDINARY_PYTHON, _HOME, _HOME, ""
    )
    assert "Get-AppxPackage" not in cmd
    assert r'C:\Users\Sam\AppData\Local\hermes\hermes-agent\venv\Scripts\python.exe -m hermes_cli.main gateway run' in cmd
    assert 'set "VIRTUAL_ENV=C:\\Users\\Sam\\AppData\\Local\\hermes\\hermes-agent\\venv"' in cmd


def test_failed_resolution_ends_quietly(monkeypatch):
    _environ(monkeypatch)
    cmd = gateway_windows._build_gateway_cmd_script(
        _PACKAGED_PYTHON, _HOME, _HOME, ""
    )
    lines = cmd.splitlines()
    # The quiet exit comes before the payload is launched.
    resolve_idx = next(i for i, line in enumerate(lines) if "Get-AppxPackage" in line)
    exit_idx = next(i for i, line in enumerate(lines) if line.strip() == "exit /b 0")
    run_idx = next(i for i, line in enumerate(lines) if "gateway run" in line)
    assert resolve_idx < exit_idx < run_idx
