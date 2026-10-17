"""Tests for NVIDIA GPU detection, availability, and version utilities."""

import subprocess
from unittest.mock import Mock, patch

from aria.helpers.nvidia import (
    check_nvidia_smi_available,
    detect_gpu_count,
    detect_nvlink,
    get_cuda_version,
    get_free_vram_per_gpu,
    get_nvidia_smi_version,
    get_total_vram_mb,
)
from aria.helpers.tests._nvidia_mocks import (
    MOCK_GPU_LIST_DUAL,
    MOCK_GPU_LIST_QUAD,
    MOCK_GPU_LIST_SINGLE,
    MOCK_GPU_LIST_WITH_EMPTY_LINES,
    MOCK_VERSION_OUTPUT,
    MOCK_VERSION_OUTPUT_ALT,
    MOCK_VERSION_OUTPUT_DEPRECATED,
    MOCK_VERSION_OUTPUT_WITH_COLON,
    MOCK_VRAM_TOTAL_DUAL,
)

# ============================================================================
# Tests for detect_gpu_count()
# ============================================================================


class TestDetectGpuCount:
    """Test suite for detect_gpu_count function."""

    def test_single_gpu(self):
        """Test detection of single GPU."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_GPU_LIST_SINGLE)
            assert detect_gpu_count() == 1

    def test_dual_gpu(self):
        """Test detection of two GPUs."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_GPU_LIST_DUAL)
            assert detect_gpu_count() == 2

    def test_quad_gpu(self):
        """Test detection of four GPUs."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_GPU_LIST_QUAD)
            assert detect_gpu_count() == 4

    def test_no_gpus_empty_output(self):
        """Test handling of empty output (no GPUs)."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="")
            assert detect_gpu_count() == 0

    def test_output_with_empty_lines(self):
        """Test that empty lines are filtered correctly."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_GPU_LIST_WITH_EMPTY_LINES
            )
            # Should still detect 2 GPUs despite empty lines
            assert detect_gpu_count() == 2

    def test_nvidia_smi_not_found(self):
        """Test handling when nvidia-smi is not installed."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            assert detect_gpu_count() == 0

    def test_nvidia_smi_fails(self):
        """Test handling when nvidia-smi command fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                1, "nvidia-smi", "Error"
            )
            assert detect_gpu_count() == 0

    def test_whitespace_only_lines(self):
        """Test handling of whitespace-only lines."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="   \n\t\n  \n")
            assert detect_gpu_count() == 0


# ============================================================================
# Tests for check_nvidia_smi_available()
# ============================================================================


class TestCheckNvidiaSmiAvailable:
    """Test suite for check_nvidia_smi_available function."""

    def test_nvidia_smi_available(self):
        """Test when nvidia-smi is available."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_VERSION_OUTPUT)
            assert check_nvidia_smi_available() is True

    def test_nvidia_smi_not_found(self):
        """Test when nvidia-smi is not installed."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            assert check_nvidia_smi_available() is False

    def test_nvidia_smi_fails(self):
        """Test when nvidia-smi command fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                1, "nvidia-smi", "Error"
            )
            assert check_nvidia_smi_available() is False

    def test_nvidia_smi_permission_denied(self):
        """Test when nvidia-smi exists but permission is denied."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                126, "nvidia-smi", "Permission denied"
            )
            assert check_nvidia_smi_available() is False


# ============================================================================
# Tests for get_cuda_version()
# ============================================================================


class TestGetCudaVersion:
    """Test suite for get_cuda_version function."""

    def test_classic_format(self):
        """Classic 'CUDA Version: 12.2' single-line format."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_VERSION_OUTPUT)
            assert get_cuda_version() == "12.2"

    def test_colon_format(self):
        """Multi-line 'CUDA Version        : 13.1' format."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_VERSION_OUTPUT_WITH_COLON
            )
            assert get_cuda_version() == "13.1"

    def test_deprecated_format(self):
        """Driver >= 610 deprecates 'CUDA version' in favour of 'CUDA UMD version'.

        The deprecated line's value is the literal word 'Deprecated', not a
        version — the regex must skip it and match the UMD line instead.
        """
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_VERSION_OUTPUT_DEPRECATED
            )
            assert get_cuda_version() == "13.3"

    def test_nvidia_smi_not_found(self):
        """Empty string when nvidia-smi is not installed."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            assert get_cuda_version() == ""

    def test_nvidia_smi_fails(self):
        """Empty string when nvidia-smi exits non-zero."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                1, "nvidia-smi", "Error"
            )
            assert get_cuda_version() == ""

    def test_unparseable_output(self):
        """Empty string when no CUDA version line is present."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="unexpected output")
            assert get_cuda_version() == ""


# ============================================================================
# Tests for get_nvidia_smi_version()
# ============================================================================


class TestGetNvidiaSmiVersion:
    """Test suite for get_nvidia_smi_version function."""

    def test_version_standard_format(self):
        """Test parsing of standard version format."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_VERSION_OUTPUT)
            version = get_nvidia_smi_version()
            assert version == "535.104.05"

    def test_version_alternative_format(self):
        """Test parsing of alternative version format."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_VERSION_OUTPUT_ALT)
            version = get_nvidia_smi_version()
            assert version == "525.85.12"

    def test_version_two_part(self):
        """Test parsing of two-part version number."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="NVIDIA-SMI 535.104")
            version = get_nvidia_smi_version()
            assert version == "535.104"

    def test_nvidia_smi_not_found(self):
        """Test handling when nvidia-smi is not installed."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            assert get_nvidia_smi_version() == ""

    def test_nvidia_smi_fails(self):
        """Test handling when nvidia-smi command fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                1, "nvidia-smi", "Error"
            )
            assert get_nvidia_smi_version() == ""

    def test_unexpected_output_format(self):
        """Test handling of unexpected output format."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout="Unexpected output format"
            )
            assert get_nvidia_smi_version() == ""

    def test_empty_output(self):
        """Test handling of empty output."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="")
            assert get_nvidia_smi_version() == ""

    def test_version_with_extra_text(self):
        """Test parsing version with extra text around it."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0,
                stdout="Some text\nNVIDIA-SMI 470.129.06\nMore text",
            )
            version = get_nvidia_smi_version()
            assert version == "470.129.06"

    def test_version_with_colon_format(self):
        """Test parsing version with 'version  :' format."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_VERSION_OUTPUT_WITH_COLON
            )
            version = get_nvidia_smi_version()
            assert version == "590.48.01"


# ============================================================================
# Integration Tests
# ============================================================================


class TestIntegration:
    """Integration tests for nvidia module functions."""

    def test_availability_check_before_operations(self):
        """Test checking availability before performing operations."""
        with patch("subprocess.run") as mock_run:
            # First call: check availability
            # Subsequent calls: actual operations
            mock_run.side_effect = [
                Mock(returncode=0, stdout=MOCK_VERSION_OUTPUT),  # available
                Mock(returncode=0, stdout=MOCK_GPU_LIST_DUAL),  # gpu count
                Mock(returncode=0, stdout=MOCK_VRAM_TOTAL_DUAL),  # total vram
            ]

            # Check if nvidia-smi is available first
            if check_nvidia_smi_available():
                gpu_count = detect_gpu_count()
                total_vram = get_total_vram_mb()

                assert gpu_count == 2
                assert total_vram == 49152

    def test_graceful_degradation_when_unavailable(self):
        """Test that all functions degrade gracefully when nvidia-smi is unavailable."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")

            # All functions should return safe defaults
            assert check_nvidia_smi_available() is False
            assert detect_gpu_count() == 0
            assert get_total_vram_mb() == 0
            assert get_free_vram_per_gpu() == []
            assert detect_nvlink() == (False, None)
            assert get_nvidia_smi_version() == ""
