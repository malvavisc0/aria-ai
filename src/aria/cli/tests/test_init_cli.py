"""Tests for the `aria init` command (``src/aria/cli/init.py``).

Covers the dry-run, non-interactive, and interactive endpoint paths.
Heavy install/download steps are mocked so the tests stay fast and hermetic.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError

import pytest
import typer
from typer.testing import CliRunner

from aria.cli.init import app
from aria.config.api import Browser, KnowledgeHub, Llm

runner = CliRunner()


@contextmanager
def _isolated_reloaded_config() -> Iterator[None]:
    environment = os.environ.copy()
    classes = (Llm, Browser, KnowledgeHub)
    attributes = {
        cls: {
            name: value
            for name, value in vars(cls).items()
            if not name.startswith("__")
        }
        for cls in classes
    }

    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(environment)
        for cls, original in attributes.items():
            for name in set(vars(cls)) - set(original):
                if not name.startswith("__"):
                    delattr(cls, name)
            for name, value in original.items():
                setattr(cls, name, value)


def _no_gpu():
    from aria.bootstrap.detect import HardwareProfile

    return HardwareProfile(
        has_nvidia_gpu=False,
        has_rocm=False,
        cuda_version="",
        vram_mb=0,
        per_gpu_vram_mb=0,
        platform="cpu",
    )


def _gpu(vram: int = 24576):
    from aria.bootstrap.detect import HardwareProfile

    return HardwareProfile(
        has_nvidia_gpu=True,
        has_rocm=False,
        cuda_version="12.8",
        vram_mb=vram,
        per_gpu_vram_mb=vram,
        platform="nvidia",
    )


def _copy_template_env(tmp_path: Path) -> None:
    """Seed an ARIA_HOME with a .env from the packaged template."""
    from importlib.resources import as_file, files

    with as_file(files("aria").joinpath(".env.example")) as src:
        (tmp_path / ".env").write_text(src.read_text(), encoding="utf-8")


def _passed_preflight():
    from aria.preflight.results import PreflightResult

    return PreflightResult(passed=True, checks=[])


def _failure(name: str, category: str):
    from aria.preflight.results import CheckResult

    return CheckResult(
        name=name, passed=False, category=category, error=f"{name} failed"
    )


def _failed_preflight(*checks):
    from aria.preflight.results import PreflightResult

    return PreflightResult(passed=False, checks=list(checks))


class _HttpStubResponse:
    def __init__(self, status: int):
        self.status = status

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@contextmanager
def _stub_endpoint_probe(
    status: int = 200, unreachable: bool = False
) -> Iterator[list]:
    """Stub ``urlopen`` at the lifecycle boundary; record the Request objects."""

    captured: list = []

    def fake_urlopen(request, timeout=None):
        captured.append(request)
        if unreachable:
            raise URLError("connection refused")
        return _HttpStubResponse(status)

    with patch("aria.server.lifecycle.urlopen", side_effect=fake_urlopen):
        yield captured


def _set_endpoint_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CHAT_OPENAI_API", "https://api.example.com/v1")
    monkeypatch.setenv("CHAT_API_KEY", "sk-test")
    monkeypatch.setenv("CHAT_MODEL", "gpt-4o")


def test_init_dry_run_writes_nothing(monkeypatch, tmp_path: Path) -> None:
    """``--dry-run`` computes the plan but writes no marker / .env / config."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    env_before = (tmp_path / ".env").read_text()

    with (
        patch("aria.cli.init.detect_hardware", return_value=_gpu()),
        patch("aria.cli.init.run_init") as mock_run,
        patch("aria.cli.init._install_binaries", return_value=[]) as mock_install,
        patch("aria.cli.init._download_models", return_value=[]) as mock_download,
        patch("aria.preflight.run_preflight_checks"),
    ):
        from aria.bootstrap import InitReport

        mock_run.return_value = InitReport(hardware=_gpu(), dry_run=True)
        result = runner.invoke(app, ["--dry-run"])

    assert result.exit_code == 0, result.output
    mock_install.assert_called_once()
    mock_download.assert_called_once()
    # Dry-run must not write the marker or touch .env.
    assert not (tmp_path / ".init-completed.json").exists()
    assert (tmp_path / ".env").read_text() == env_before
    assert mock_run.call_args.kwargs.get("dry_run") is True


_preflight_ran = {"done": False}


def _preflight_sees_prompted_endpoint():
    assert os.environ.get("CHAT_OPENAI_API") == "https://remote.example.com/v1"
    assert os.environ.get("CHAT_API_KEY") == "sk-prompted"
    assert os.environ.get("CHAT_MODEL") == "gpt-4o-mini"
    _preflight_ran["done"] = True
    return _passed_preflight()


def test_interactive_endpoint_probe_uses_prompted_values(
    monkeypatch, tmp_path: Path
) -> None:
    """The probe must hit the prompted URL with the prompted key and the
    writer must persist the prompted endpoint to .env."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    _preflight_ran["done"] = False

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_gpu()),
        patch("aria.cli.init_mode._stdin_is_tty", return_value=True),
        patch(
            "typer.prompt",
            side_effect=[
                "https://remote.example.com/v1",
                "sk-prompted",
                "gpt-4o-mini",
            ],
        ),
        patch("aria.cli.init._install_binaries", return_value=[]),
        patch("aria.cli.init._download_models", return_value=[]),
        patch(
            "aria.preflight.run_preflight_checks",
            side_effect=_preflight_sees_prompted_endpoint,
        ),
        _stub_endpoint_probe() as captured,
    ):
        result = runner.invoke(app, [])

    assert result.exit_code == 0, result.output
    assert _preflight_ran["done"] is True
    assert len(captured) == 1
    assert captured[0].full_url == "https://remote.example.com/v1/models"
    assert captured[0].headers.get("Authorization") == "Bearer sk-prompted"
    env = (tmp_path / ".env").read_text()
    assert "CHAT_OPENAI_API = https://remote.example.com/v1" in env
    assert "CHAT_API_KEY = sk-prompted" in env
    assert "CHAT_MODEL = gpt-4o-mini" in env
    assert (tmp_path / ".init-completed.json").exists()


def test_interactive_endpoint_probe_failure_aborts_before_env_write(
    monkeypatch, tmp_path: Path
) -> None:
    """Probe failure → non-zero exit; .env keeps the template values and no
    marker is written (fail fast at init)."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_gpu()),
        patch("aria.cli.init_mode._stdin_is_tty", return_value=True),
        patch(
            "typer.prompt",
            side_effect=[
                "https://remote.example.com/v1",
                "sk-prompted",
                "gpt-4o-mini",
            ],
        ),
        _stub_endpoint_probe(unreachable=True),
    ):
        result = runner.invoke(app, [])

    assert result.exit_code != 0
    assert "unreachable" in result.output.lower()
    env = (tmp_path / ".env").read_text()
    assert "CHAT_OPENAI_API = https://remote.example.com/v1" not in env
    assert not (tmp_path / ".init-completed.json").exists()


def test_interactive_summary_notes_vision_off(monkeypatch, tmp_path: Path):
    """With vision off in interactive mode, the summary names the flag."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_gpu()),
        patch("aria.cli.init_mode._stdin_is_tty", return_value=True),
        patch(
            "typer.prompt",
            side_effect=["http://localhost:9090/v1", "sk-aria", "local-model"],
        ),
        patch("aria.cli.init._install_binaries", return_value=[]),
        patch("aria.cli.init._download_models", return_value=[]),
        patch(
            "aria.preflight.run_preflight_checks",
            return_value=_passed_preflight(),
        ),
        _stub_endpoint_probe(),
    ):
        result = runner.invoke(app, [])

    assert result.exit_code == 0, result.output
    flat = " ".join(result.output.split())
    assert "re-run with --with-vision to enable" in flat


def test_init_non_interactive_from_env(monkeypatch, tmp_path: Path) -> None:
    """``--non-interactive`` uses endpoint env vars without prompts and
    writes the marker."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    _set_endpoint_env(monkeypatch)

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_no_gpu()),
        patch("aria.cli.init._install_binaries", return_value=[]),
        patch("aria.cli.init._download_models", return_value=[]),
        patch("aria.preflight.run_preflight_checks", return_value=_passed_preflight()),
    ):
        result = runner.invoke(app, ["--non-interactive"])

    assert result.exit_code == 0, result.output
    assert (tmp_path / ".init-completed.json").exists()


def test_init_non_interactive_missing_endpoint_env_aborts(
    monkeypatch, tmp_path: Path
) -> None:
    """No endpoint env + no flags → clear error, no marker."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    monkeypatch.delenv("CHAT_OPENAI_API", raising=False)
    monkeypatch.delenv("CHAT_MODEL", raising=False)
    monkeypatch.delenv("CHAT_API_KEY", raising=False)

    with patch("aria.cli.init.detect_hardware", return_value=_no_gpu()):
        result = runner.invoke(app, ["--non-interactive"])

    assert result.exit_code != 0
    assert "missing" in result.output.lower()
    assert not (tmp_path / ".init-completed.json").exists()


def test_init_non_interactive_readonly_env_tolerated(
    monkeypatch, tmp_path: Path
) -> None:
    """A read-only .env (Docker ``:ro`` mount) is tolerated: the env write
    is skipped, but the completion marker still runs."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    env = tmp_path / ".env"
    env.chmod(0o444)  # read-only
    _set_endpoint_env(monkeypatch)

    try:
        with (
            _isolated_reloaded_config(),
            patch("aria.cli.init.detect_hardware", return_value=_no_gpu()),
            patch("aria.cli.init._install_binaries", return_value=[]),
            patch("aria.cli.init._download_models", return_value=[]),
            patch(
                "aria.preflight.run_preflight_checks",
                return_value=_passed_preflight(),
            ),
        ):
            result = runner.invoke(app, ["--non-interactive"])
    finally:
        env.chmod(0o644)

    assert result.exit_code == 0, result.output
    assert (tmp_path / ".init-completed.json").exists()


def test_install_failure_leaves_no_marker(monkeypatch, tmp_path: Path) -> None:
    """A raising install step aborts the run; marker and .env stay untouched."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    env_before = (tmp_path / ".env").read_text()
    _set_endpoint_env(monkeypatch)

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_no_gpu()),
        patch(
            "aria.cli.init._install_binaries",
            side_effect=RuntimeError("install boom"),
        ),
        patch("aria.cli.init._download_models", return_value=[]),
    ):
        result = runner.invoke(app, ["--non-interactive"])

    assert result.exit_code != 0
    assert not (tmp_path / ".init-completed.json").exists()
    assert (tmp_path / ".env").read_text() == env_before


def test_preflight_failure_aborts_before_marker(monkeypatch, tmp_path: Path) -> None:
    """A failing models-category check → exit 1, no marker."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    _set_endpoint_env(monkeypatch)

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_no_gpu()),
        patch("aria.cli.init._install_binaries", return_value=[]),
        patch("aria.cli.init._download_models", return_value=[]),
        patch(
            "aria.preflight.run_preflight_checks",
            return_value=_failed_preflight(_failure("embeddings model", "models")),
        ),
    ):
        result = runner.invoke(app, ["--non-interactive"])

    assert result.exit_code == 1
    assert not (tmp_path / ".init-completed.json").exists()


def test_dry_run_without_endpoint_env_succeeds(monkeypatch, tmp_path: Path) -> None:
    """Dry-run without endpoint env prints the plan and exits 0."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)

    with (
        patch("aria.cli.init.detect_hardware", return_value=_no_gpu()),
        patch("aria.cli.init.run_init") as mock_run,
        patch("aria.cli.init._install_binaries", return_value=[]),
        patch("aria.cli.init._download_models", return_value=[]),
    ):
        from aria.bootstrap import InitReport

        mock_run.return_value = InitReport(hardware=_no_gpu(), dry_run=True)
        result = runner.invoke(app, ["--dry-run"])

    assert result.exit_code == 0, result.output
    assert mock_run.call_args.kwargs.get("dry_run") is True
    assert not (tmp_path / ".init-completed.json").exists()


def test_endpoint_flags_partial_rejected() -> None:
    """Any of --endpoint-url/--api-key/--model → all three are required."""
    from aria.cli.init_mode import _endpoint_fields

    with pytest.raises(typer.BadParameter) as excinfo:
        _endpoint_fields("https://x.example/v1", None, None)

    message = str(excinfo.value)
    assert "--api-key" in message
    assert "--model" in message


def test_interactive_init_skips_prompts_when_endpoint_configured(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Re-running init keeps an existing endpoint instead of asking again."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    _set_endpoint_env(monkeypatch)

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_gpu()),
        patch("aria.cli.init_mode._stdin_is_tty", return_value=True),
        patch("typer.prompt", side_effect=AssertionError("must not prompt")),
        patch("aria.cli.init._install_binaries", return_value=[]),
        patch("aria.cli.init._download_models", return_value=[]),
        patch(
            "aria.preflight.run_preflight_checks",
            return_value=_passed_preflight(),
        ),
    ):
        result = runner.invoke(app, [])

    assert result.exit_code == 0, result.output
    assert "Using existing endpoint configuration" in result.output
    assert "gpt-4o" in result.output
    assert (tmp_path / ".init-completed.json").exists()


def test_endpoint_flags_write_endpoint(monkeypatch, tmp_path: Path) -> None:
    """All three flags given → endpoint is probed, normalized, persisted."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_gpu()),
        patch("aria.cli.init._install_binaries", return_value=[]),
        patch("aria.cli.init._download_models", return_value=[]),
        patch(
            "aria.preflight.run_preflight_checks",
            return_value=_passed_preflight(),
        ),
        _stub_endpoint_probe() as captured,
    ):
        result = runner.invoke(
            app,
            [
                "--endpoint-url",
                "  https://x.example/v1/  ",
                "--api-key",
                " sk-flag ",
                "--model",
                " flag-model ",
            ],
        )

    assert result.exit_code == 0, result.output
    assert len(captured) == 1
    assert captured[0].full_url == "https://x.example/v1/models"
    assert captured[0].headers.get("Authorization") == "Bearer sk-flag"
    env = (tmp_path / ".env").read_text()
    assert "CHAT_OPENAI_API = https://x.example/v1" in env
    assert "CHAT_API_KEY = sk-flag" in env
    assert "CHAT_MODEL = flag-model" in env
    assert (tmp_path / ".init-completed.json").exists()


def test_endpoint_flags_probe_failure_aborts_before_env_write(
    monkeypatch, tmp_path: Path
) -> None:
    """Flags get the same fail-fast probe as interactive prompts."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    env_before = (tmp_path / ".env").read_text()

    with (
        _isolated_reloaded_config(),
        patch("aria.cli.init.detect_hardware", return_value=_gpu()),
        _stub_endpoint_probe(unreachable=True),
    ):
        result = runner.invoke(
            app,
            [
                "--endpoint-url",
                "https://x.example/v1",
                "--api-key",
                "sk-flag",
                "--model",
                "flag-model",
            ],
        )

    assert result.exit_code != 0
    assert "unreachable" in result.output.lower()
    assert (tmp_path / ".env").read_text() == env_before
    assert not (tmp_path / ".init-completed.json").exists()


def test_readonly_env_with_flag_endpoint_applies_in_memory(
    monkeypatch, tmp_path: Path
) -> None:
    """A read-only .env cannot persist flags, but init applies them for this
    run and says so instead of silently dropping them."""
    monkeypatch.setenv("ARIA_HOME", str(tmp_path))
    _copy_template_env(tmp_path)
    env = tmp_path / ".env"
    env.chmod(0o444)
    env_before = env.read_text()

    try:
        with (
            _isolated_reloaded_config(),
            patch("aria.cli.init.detect_hardware", return_value=_no_gpu()),
            patch("aria.cli.init._install_binaries", return_value=[]),
            patch("aria.cli.init._download_models", return_value=[]),
            patch(
                "aria.preflight.run_preflight_checks",
                return_value=_passed_preflight(),
            ),
            _stub_endpoint_probe(),
        ):
            result = runner.invoke(
                app,
                [
                    "--endpoint-url",
                    "https://x.example/v1",
                    "--api-key",
                    "sk-flag",
                    "--model",
                    "flag-model",
                ],
            )
            assert os.environ["CHAT_OPENAI_API"] == "https://x.example/v1"
            assert os.environ["CHAT_API_KEY"] == "sk-flag"
            assert os.environ["CHAT_MODEL"] == "flag-model"
    finally:
        env.chmod(0o644)

    assert result.exit_code == 0, result.output
    assert "read-only" in result.output.lower()
    assert "in memory" in result.output.lower()
    assert env.read_text() == env_before
    assert (tmp_path / ".init-completed.json").exists()


def test_download_embeddings_prefetches_onnx(monkeypatch, tmp_path: Path) -> None:
    """The default ONNX embeddings model is actually prefetched by init."""
    from aria.cli.init import _download_embeddings
    from aria.config.models import Embeddings

    cache = tmp_path / "fastembed"
    monkeypatch.setenv("EMBEDDINGS_MODEL", "BAAI/bge-small-en-v1.5")
    monkeypatch.setenv("EMBED_MODEL_PATH", "")
    monkeypatch.setattr(Embeddings, "backend", "onnx")
    monkeypatch.setattr(Embeddings, "fastembed_cache", str(cache))
    monkeypatch.setattr(Embeddings, "threads", 2)
    monkeypatch.setattr(Embeddings, "onnx_file", "")

    calls = []

    def fake_prefetch(source, **kwargs):
        calls.append((source, kwargs))

    from aria.llm import _embeddings_onnx

    monkeypatch.setattr(_embeddings_onnx, "prefetch_fastembed_model", fake_prefetch)

    assert _download_embeddings() == ["embeddings"]
    assert calls[0][0] == "BAAI/bge-small-en-v1.5"
    assert calls[0][1]["cache_dir"] == str(cache)


def test_download_docling_model_skipped_for_markitdown(monkeypatch) -> None:
    from aria.cli.init import _download_docling_model
    from aria.config.pdf import Pdf

    monkeypatch.setattr(Pdf, "backend", "markitdown")
    assert _download_docling_model() is None


def test_install_binaries_skips_docling_for_markitdown(monkeypatch) -> None:
    from aria.cli.init import _install_binaries
    from aria.config.api import Browser
    from aria.config.pdf import Pdf

    monkeypatch.setattr(Pdf, "backend", "markitdown")
    monkeypatch.setattr(Browser, "is_available", staticmethod(lambda: True))

    installs = []
    monkeypatch.setattr(
        "aria.scripts.docling.install_docling", lambda: installs.append("docling")
    )
    assert _install_binaries(dry_run=False) == []
    assert installs == []
