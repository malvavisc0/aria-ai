"""Tests for detailed NVIDIA GPU metadata parsing."""

import subprocess
from unittest.mock import Mock, patch

from aria.helpers.nvidia import GPUMetadata, detect_gpus_with_details
from aria.helpers.tests._nvidia_mocks import (
    MOCK_GPU_DETAILS_DISPLAY_VARIATIONS,
    MOCK_GPU_DETAILS_DUAL,
    MOCK_GPU_DETAILS_EMPTY_VALUES,
    MOCK_GPU_DETAILS_INVALID_NUMBERS,
    MOCK_GPU_DETAILS_MALFORMED,
    MOCK_GPU_DETAILS_SINGLE,
    MOCK_GPU_DETAILS_WITH_UNITS,
)

# ============================================================================
# Tests for detect_gpus_with_details()
# ============================================================================


class TestDetectGpusWithDetails:
    """Test suite for detect_gpus_with_details function."""

    def test_single_gpu_with_details(self):
        """Test detection of single GPU with full details."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_GPU_DETAILS_SINGLE)
            gpus = detect_gpus_with_details()

        assert gpus == [
            GPUMetadata(
                index=0,
                name="NVIDIA GeForce RTX 3090",
                uuid="GPU-12345678-1234-1234-1234-123456789012",
                total_memory=24576,
                used_memory=12288,
                free_memory=12288,
                memory_utilization=50.0,
                power_limit=350,
                power_draw=280,
                temperature=65,
                fan_speed=45,
                driver_version="535.104.05",
                display_active=True,
                compute_mode="Default",
            )
        ]

    def test_dual_gpu_with_details(self):
        """Test detection of two GPUs with different states."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=MOCK_GPU_DETAILS_DUAL)
            gpus = detect_gpus_with_details()

        assert gpus == [
            GPUMetadata(
                index=0,
                name="NVIDIA GeForce RTX 3090",
                uuid="GPU-12345678-1234-1234-1234-123456789012",
                total_memory=24576,
                used_memory=12288,
                free_memory=12288,
                memory_utilization=50.0,
                power_limit=350,
                power_draw=280,
                temperature=65,
                fan_speed=45,
                driver_version="535.104.05",
                display_active=True,
                compute_mode="Default",
            ),
            GPUMetadata(
                index=1,
                name="NVIDIA GeForce RTX 3090",
                uuid="GPU-87654321-4321-4321-4321-210987654321",
                total_memory=24576,
                used_memory=8192,
                free_memory=16384,
                memory_utilization=33.33,
                power_limit=350,
                power_draw=250,
                temperature=58,
                fan_speed=40,
                driver_version="535.104.05",
                display_active=False,
                compute_mode="Default",
            ),
        ]

    def test_gpu_with_unit_suffixes(self):
        """Test parsing values with unit suffixes (W, C, %)."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_GPU_DETAILS_WITH_UNITS
            )
            gpus = detect_gpus_with_details()

            assert len(gpus) == 1
            gpu = gpus[0]

            # Should correctly parse values with units
            assert gpu.power_limit == 350
            assert gpu.power_draw == 280
            assert gpu.temperature == 65
            assert gpu.fan_speed == 45

    def test_empty_output(self):
        """Test handling of empty output."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout="")
            gpus = detect_gpus_with_details()
            assert gpus == []

    def test_malformed_csv_line(self):
        """Test handling of malformed CSV with insufficient columns."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_GPU_DETAILS_MALFORMED
            )
            gpus = detect_gpus_with_details()
            # Should skip malformed lines
            assert gpus == []

    def test_invalid_numeric_values(self):
        """Test handling of invalid numeric values in memory fields."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_GPU_DETAILS_INVALID_NUMBERS
            )
            gpus = detect_gpus_with_details()
            # Should skip lines with invalid numbers
            assert gpus == []

    def test_empty_field_values(self):
        """Test handling of empty field values."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_GPU_DETAILS_EMPTY_VALUES
            )
            gpus = detect_gpus_with_details()

            assert len(gpus) == 1
            gpu = gpus[0]

            # Empty values should default to 0
            assert gpu.total_memory == 0
            assert gpu.used_memory == 0
            assert gpu.free_memory == 0
            assert gpu.memory_utilization == 0.0
            assert gpu.power_limit == 0
            assert gpu.power_draw == 0
            assert gpu.temperature == 0
            assert gpu.fan_speed == 0

    def test_display_active_variations(self):
        """Test different variations of display_active field."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_GPU_DETAILS_DISPLAY_VARIATIONS
            )
            gpus = detect_gpus_with_details()

            assert len(gpus) == 4
            # "enabled" (lowercase)
            assert gpus[0].display_active is True
            # "ENABLED" (uppercase)
            assert gpus[1].display_active is True
            # "Disabled"
            assert gpus[2].display_active is False
            # "disabled"
            assert gpus[3].display_active is False

    def test_nvidia_smi_not_found(self):
        """Test handling when nvidia-smi is not installed."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = FileNotFoundError("nvidia-smi not found")
            gpus = detect_gpus_with_details()
            assert gpus == []

    def test_nvidia_smi_fails(self):
        """Test handling when nvidia-smi command fails."""
        with patch("subprocess.run") as mock_run:
            mock_run.side_effect = subprocess.CalledProcessError(
                1, "nvidia-smi", "Error"
            )
            gpus = detect_gpus_with_details()
            assert gpus == []

    def test_output_with_empty_lines(self):
        """Test that empty lines are filtered correctly."""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(
                returncode=0, stdout=MOCK_GPU_DETAILS_SINGLE + "\n\n\n"
            )
            gpus = detect_gpus_with_details()
            assert len(gpus) == 1

    def test_zero_total_memory(self):
        """Test handling of zero total memory (edge case)."""
        mock_data = (
            """0, GPU, UUID, 0, 0, 0, Default, 535.104.05, 350, 280, 65, 45, Enabled"""
        )
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=mock_data)
            gpus = detect_gpus_with_details()

            assert len(gpus) == 1
            assert gpus[0].memory_utilization == 0.0

    def test_float_values_in_memory(self):
        """Test handling of float values in memory fields."""
        mock_data = """0, GPU, UUID, 24576.5, 12288.3, 12288.2, Default, 535.104.05, 350, 280, 65, 45, Enabled"""
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = Mock(returncode=0, stdout=mock_data)
            gpus = detect_gpus_with_details()

            assert len(gpus) == 1
            # Should convert floats to ints
            assert gpus[0].total_memory == 24576
            assert gpus[0].used_memory == 12288
            assert gpus[0].free_memory == 12288
