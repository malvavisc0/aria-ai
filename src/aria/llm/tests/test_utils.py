"""Tests for LLM instruction-context utilities."""

from types import SimpleNamespace

import pytest

from aria.llm import _utils


def test_default_shell_uses_shell_environment(monkeypatch) -> None:
    monkeypatch.setenv("SHELL", "/bin/fish")

    assert _utils._default_shell() == "fish"


def test_default_shell_uses_account_shell_when_environment_missing(monkeypatch) -> None:
    monkeypatch.delenv("SHELL", raising=False)
    user = type("User", (), {"pw_shell": "/bin/zsh"})()
    monkeypatch.setattr("pwd.getpwuid", lambda _uid: user)

    assert _utils._default_shell() == "zsh"


def test_gpu_line_lists_detected_devices(monkeypatch) -> None:
    gpus = [
        SimpleNamespace(name="NVIDIA RTX 3090", total_memory=24576),
        SimpleNamespace(name="NVIDIA RTX 3090", total_memory=24576),
    ]
    monkeypatch.setattr("aria.helpers.nvidia.detect_gpus_with_details", lambda: gpus)

    assert _utils._gpu_line() == (
        "- **GPU**: NVIDIA RTX 3090 (24 GiB VRAM), NVIDIA RTX 3090 (24 GiB VRAM)"
    )


def test_gpu_line_omitted_when_no_gpu_detected(monkeypatch) -> None:
    monkeypatch.setattr("aria.helpers.nvidia.detect_gpus_with_details", lambda: [])
    assert _utils._gpu_line() is None


def test_host_timezone_prefers_the_tz_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "America/New_York")

    assert _utils.host_timezone() == "America/New_York"


def test_localtime_symlink_resolves_the_zone_name(tmp_path) -> None:
    zone = tmp_path / "usr" / "share" / "zoneinfo" / "Europe" / "Berlin"
    zone.parent.mkdir(parents=True)
    zone.touch()
    localtime = tmp_path / "localtime"
    localtime.symlink_to(zone)

    assert _utils._timezone_from_localtime(str(localtime)) == "Europe/Berlin"


def test_timezone_file_supplies_the_zone_name(tmp_path) -> None:
    configured = tmp_path / "timezone"
    configured.write_text("Europe/Berlin\n", encoding="utf-8")

    assert _utils._timezone_from_file(str(configured)) == "Europe/Berlin"


def test_unit_conventions_use_metric_outside_the_us() -> None:
    conventions = _utils.unit_conventions("Europe/Berlin")

    assert conventions.units == "metric"
    assert conventions.temperature == "°C"
    assert conventions.clock == "24-hour"
    assert conventions.describe() == "metric units (km, m, kg) · °C · 24-hour clock"


def test_unit_conventions_use_customary_units_in_us_zones() -> None:
    conventions = _utils.unit_conventions("America/New_York")

    assert conventions.units == "imperial"
    assert conventions.temperature == "°F"
    assert conventions.clock == "12-hour"
    assert (
        conventions.describe() == "US customary units (mi, ft, lb) · °F · 12-hour clock"
    )


def test_unit_conventions_treat_non_us_america_as_metric() -> None:
    assert _utils.unit_conventions("America/Toronto").units == "metric"


def test_instructions_extras_state_the_host_conventions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("TZ", "America/New_York")
    monkeypatch.setattr("aria.helpers.nvidia.detect_gpus_with_details", lambda: [])

    extras = _utils.get_instructions_extras("aria")

    assert "(America/New_York)" in extras
    assert (
        "- **Conventions**: US customary units (mi, ft, lb) · °F · 12-hour clock"
        in extras
    )
