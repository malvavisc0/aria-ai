"""Tests for NVIDIA VRAM accounting and NVLink detection."""

import subprocess
from unittest.mock import Mock, patch

from aria.helpers.nvidia import (
    detect_nvlink,
    get_free_vram_per_gpu,
    get_total_vram_mb,
)
from aria.helpers.tests._nvidia_mocks import (
    MOCK_NVLINK_TOPOLOGY_BONDED,
    MOCK_NVLINK_TOPOLOGY_NO_NVLINK,
    MOCK_NVLINK_TOPOLOGY_WITH_NVLINK,
    MOCK_VRAM_FREE_DUAL,
    MOCK_VRAM_TOTAL_DUAL,
    MOCK_VRAM_TOTAL_QUAD,
    MOCK_VRAM_TOTAL_SINGLE,
)

# ============================================================================
# Tests for get_total_vram_mb()
# ============================================================================


class TestGetTotalVramMb:
    """Test suite for get_total_vram_mb function."""

    def test_single_gpu_vram(self):
        """Test VRAM calculation for single GPU."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_VRAM_TOTAL_SINGLE)
            assert get_total_vram_mb() == 24576

    def test_dual_gpu_vram(self):
        """Test VRAM calculation for two GPUs."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_VRAM_TOTAL_DUAL)
            assert get_total_vram_mb() == 49152  # 24576 * 2

    def test_quad_gpu_vram(self):
        """Test VRAM calculation for four GPUs."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_VRAM_TOTAL_QUAD)
            assert get_total_vram_mb() == 98304  # 24576 * 4

    def test_empty_output(self):
        """Test handling of empty output."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="")
            assert get_total_vram_mb() == 0

    def test_nvidia_smi_not_found(self):
        """Test handling when nvidia-smi is not installed."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            assert get_total_vram_mb() == 0

    def test_nvidia_smi_fails(self):
        """Test handling when nvidia-smi command fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                1, "nvidia-smi", "Error"
            )
            assert get_total_vram_mb() == 0

    def test_invalid_vram_values(self):
        """Test handling of non-numeric VRAM values."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="invalid\ndata")
            assert get_total_vram_mb() == 0

    def test_mixed_valid_invalid_values(self):
        """Test handling of mixed valid and invalid values."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="24576\ninvalid\n16384")
            # Should fail on first invalid value
            assert get_total_vram_mb() == 0

    def test_vram_with_empty_lines(self):
        """Test that empty lines are filtered correctly."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="24576\n\n24576\n")
            assert get_total_vram_mb() == 49152


# ============================================================================
# Tests for get_free_vram_per_gpu()
# ============================================================================


class TestGetFreeVramPerGpu:
    """Test suite for get_free_vram_per_gpu function."""

    def test_dual_gpu_free_vram(self):
        """Test free VRAM for two GPUs."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_VRAM_FREE_DUAL)
            result = get_free_vram_per_gpu()
            assert result == [20480, 22528]

    def test_single_gpu_free_vram(self):
        """Test free VRAM for single GPU."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="20480")
            result = get_free_vram_per_gpu()
            assert result == [20480]

    def test_empty_output(self):
        """Test handling of empty output."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="")
            assert get_free_vram_per_gpu() == []

    def test_output_with_empty_lines(self):
        """Test that empty lines are filtered correctly."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="20480\n\n22528\n")
            result = get_free_vram_per_gpu()
            assert result == [20480, 22528]

    def test_nvidia_smi_not_found(self):
        """Test handling when nvidia-smi is not installed."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            assert get_free_vram_per_gpu() == []

    def test_nvidia_smi_fails(self):
        """Test handling when nvidia-smi command fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                1, "nvidia-smi", "Error"
            )
            assert get_free_vram_per_gpu() == []

    def test_invalid_vram_values(self):
        """Test handling of non-numeric VRAM values."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="invalid\ndata")
            assert get_free_vram_per_gpu() == []

    def test_quad_gpu_free_vram(self):
        """Test free VRAM for four GPUs."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout="20480\n22528\n18432\n21504"
            )
            result = get_free_vram_per_gpu()
            assert result == [20480, 22528, 18432, 21504]
            assert len(result) == 4


# ============================================================================
# Tests for detect_nvlink()
# ============================================================================


class TestDetectNvlink:
    """Test suite for detect_nvlink function."""

    def test_nvlink_detected(self):
        """Test detection of NVLink connectivity."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_NVLINK_TOPOLOGY_WITH_NVLINK
            )
            has_nvlink, bond_type = detect_nvlink()
            assert has_nvlink is True
            assert bond_type is None  # No "Bonded" keyword in this output

    def test_nvlink_with_bonding(self):
        """Test detection of NVLink with bonding."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_NVLINK_TOPOLOGY_BONDED
            )
            has_nvlink, bond_type = detect_nvlink()
            assert has_nvlink is True
            assert bond_type == "Bonded"

    def test_no_nvlink(self):
        """Test when no NVLink is present (PCIe only)."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_NVLINK_TOPOLOGY_NO_NVLINK
            )
            has_nvlink, bond_type = detect_nvlink()
            assert has_nvlink is False
            assert bond_type is None

    def test_empty_topology_output(self):
        """Test handling of empty topology output."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="")
            has_nvlink, bond_type = detect_nvlink()
            assert has_nvlink is False
            assert bond_type is None

    def test_nvidia_smi_not_found(self):
        """Test handling when nvidia-smi is not installed."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            has_nvlink, bond_type = detect_nvlink()
            assert has_nvlink is False
            assert bond_type is None

    def test_nvidia_smi_fails(self):
        """Test handling when nvidia-smi command fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                1, "nvidia-smi", "Error"
            )
            has_nvlink, bond_type = detect_nvlink()
            assert has_nvlink is False
            assert bond_type is None

    def test_nvlink_different_versions(self):
        """Test detection of different NVLink versions."""
        topologies = [
            "GPU0  X  NV1\nGPU1 NV1  X",
            "GPU0  X  NV2\nGPU1 NV2  X",
            "GPU0  X  NV4\nGPU1 NV4  X",
            "GPU0  X  NV8\nGPU1 NV8  X",
        ]
        for topology in topologies:
            with patch("subprocess.run") as mock_run:
                mock_run.return_value = Mock(returncode=0, stdout=topology)
                has_nvlink, _ = detect_nvlink()
                assert has_nvlink is True
