"""Shared mock data for NVIDIA helper tests."""

# ============================================================================
# Mock Data Constants
# ============================================================================

MOCK_GPU_LIST_SINGLE = "GPU 0: NVIDIA GeForce RTX 3090 (UUID: GPU-xxx)"

MOCK_GPU_LIST_DUAL = """GPU 0: NVIDIA GeForce RTX 3090 (UUID: GPU-xxx)
GPU 1: NVIDIA GeForce RTX 3090 (UUID: GPU-yyy)"""

MOCK_GPU_LIST_QUAD = """GPU 0: NVIDIA GeForce RTX 3090 (UUID: GPU-aaa)
GPU 1: NVIDIA GeForce RTX 3090 (UUID: GPU-bbb)
GPU 2: NVIDIA GeForce RTX 3090 (UUID: GPU-ccc)
GPU 3: NVIDIA GeForce RTX 3090 (UUID: GPU-ddd)"""

MOCK_GPU_LIST_WITH_EMPTY_LINES = """GPU 0: NVIDIA GeForce RTX 3090 (UUID: GPU-xxx)

GPU 1: NVIDIA GeForce RTX 3090 (UUID: GPU-yyy)
"""

MOCK_VRAM_TOTAL_SINGLE = "24576"

MOCK_VRAM_TOTAL_DUAL = """24576
24576"""

MOCK_VRAM_TOTAL_QUAD = """24576
24576
24576
24576"""

MOCK_VRAM_FREE_DUAL = """20480
22528"""

MOCK_NVLINK_TOPOLOGY_WITH_NVLINK = """    GPU0    GPU1
GPU0     X      NV4
GPU1    NV4      X

Legend:

  X    = Self
  SYS  = Connection traversing PCIe as well as the SMP interconnect between NUMA nodes (e.g., QPI/UPI)
  NODE = Connection traversing PCIe as well as the interconnect between PCIe Host Bridges within a NUMA node
  PHB  = Connection traversing PCIe as well as a PCIe Host Bridge (typically the CPU)
  PXB  = Connection traversing multiple PCIe bridges (without traversing the PCIe Host Bridge)
  PIX  = Connection traversing at most a single PCIe bridge
  NV#  = Connection traversing a bonded set of # NVLinks"""

MOCK_NVLINK_TOPOLOGY_NO_NVLINK = """    GPU0    GPU1
GPU0     X      SYS
GPU1    SYS      X"""

MOCK_NVLINK_TOPOLOGY_BONDED = """    GPU0    GPU1
GPU0     X      NV2
GPU1    NV2      X

Bonded"""

MOCK_VERSION_OUTPUT = (
    """NVIDIA-SMI 535.104.05    Driver Version: 535.104.05    CUDA Version: 12.2"""
)

MOCK_VERSION_OUTPUT_ALT = """NVIDIA-SMI 525.85.12
Driver Version: 525.85.12
CUDA Version: 12.0"""

MOCK_VERSION_OUTPUT_WITH_COLON = """NVIDIA-SMI version  : 590.48.01
NVML version        : 590.48
DRIVER version      : 590.48.01
CUDA Version        : 13.1"""

MOCK_VERSION_OUTPUT_DEPRECATED = """NVIDIA-SMI version  : 610.57.04
NVML version        : 610.57
DRIVER version      : Deprecated, see "KMD version" instead
CUDA version        : Deprecated, see "CUDA UMD version" instead
KMD version         : 610.57.04
CUDA UMD version    : 13.3"""

# Mock data for detect_gpus_with_details()
MOCK_GPU_DETAILS_SINGLE = """0, NVIDIA GeForce RTX 3090, GPU-12345678-1234-1234-1234-123456789012, 24576, 12288, 12288, Default, 535.104.05, 350, 280, 65, 45, Enabled"""

MOCK_GPU_DETAILS_DUAL = """0, NVIDIA GeForce RTX 3090, GPU-12345678-1234-1234-1234-123456789012, 24576, 12288, 12288, Default, 535.104.05, 350, 280, 65, 45, Enabled
1, NVIDIA GeForce RTX 3090, GPU-87654321-4321-4321-4321-210987654321, 24576, 8192, 16384, Default, 535.104.05, 350, 250, 58, 40, Disabled"""

MOCK_GPU_DETAILS_WITH_UNITS = """0, NVIDIA GeForce RTX 3090, GPU-12345678-1234-1234-1234-123456789012, 24576, 12288, 12288, Default, 535.104.05, 350W, 280W, 65C, 45%, Enabled"""

MOCK_GPU_DETAILS_MALFORMED = """0, NVIDIA GeForce RTX 3090, GPU-12345678"""

MOCK_GPU_DETAILS_INVALID_NUMBERS = """0, NVIDIA GeForce RTX 3090, GPU-12345678-1234-1234-1234-123456789012, invalid, 12288, 12288, Default, 535.104.05, 350, 280, 65, 45, Enabled"""

MOCK_GPU_DETAILS_EMPTY_VALUES = """0, NVIDIA GeForce RTX 3090, GPU-12345678-1234-1234-1234-123456789012, , , , Default, 535.104.05, , , , , Enabled"""

MOCK_GPU_DETAILS_DISPLAY_VARIATIONS = """0, GPU1, UUID1, 24576, 12288, 12288, Default, 535.104.05, 350, 280, 65, 45, enabled
1, GPU2, UUID2, 24576, 12288, 12288, Default, 535.104.05, 350, 280, 65, 45, ENABLED
2, GPU3, UUID3, 24576, 12288, 12288, Default, 535.104.05, 350, 280, 65, 45, Disabled
3, GPU4, UUID4, 24576, 12288, 12288, Default, 535.104.05, 350, 280, 65, 45, disabled"""
