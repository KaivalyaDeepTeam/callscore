"""
Device management for Mac M3 (MPS), Ubuntu (CUDA), and CPU.
"""
import os
import torch
from enum import Enum
from dataclasses import dataclass
from typing import Optional
import platform

from ..utils.logger import get_logger, console

# MPS Optimization: Prevent Metal from reserving too much memory
# This is critical for M1/M2/M3 Macs with limited unified memory
if torch.backends.mps.is_available():
    os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.0")
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")


class DeviceType(Enum):
    """Supported device types."""
    CPU = "cpu"
    CUDA = "cuda"
    MPS = "mps"
    AUTO = "auto"


@dataclass
class DeviceInfo:
    """Information about the selected device."""
    device: torch.device
    dtype: torch.dtype
    device_name: str
    memory_gb: Optional[float] = None


class DeviceManager:
    """
    Manages device selection across Mac M3, Ubuntu GPU, and CPU.

    Supports:
    - Mac M1/M2/M3: MPS (Metal Performance Shaders)
    - Ubuntu/Linux: CUDA (NVIDIA GPU)
    - Fallback: CPU
    """

    def __init__(self, preferred: str = "auto"):
        """
        Initialize DeviceManager.

        Args:
            preferred: Device preference - "auto", "cpu", "cuda", "mps"
        """
        self.logger = get_logger(self.__class__.__name__)
        self.preferred = DeviceType(preferred.lower())
        self._device_info: Optional[DeviceInfo] = None

    def get_device(self) -> torch.device:
        """Get the selected torch device."""
        return self.get_device_info().device

    def get_dtype(self) -> torch.dtype:
        """Get optimal dtype for the device."""
        return self.get_device_info().dtype

    def get_device_info(self) -> DeviceInfo:
        """Get complete device information."""
        if self._device_info is not None:
            return self._device_info

        if self.preferred == DeviceType.AUTO:
            self._device_info = self._auto_select()
        elif self.preferred == DeviceType.CUDA:
            self._device_info = self._select_cuda()
        elif self.preferred == DeviceType.MPS:
            self._device_info = self._select_mps()
        else:
            self._device_info = self._select_cpu()

        return self._device_info

    def _auto_select(self) -> DeviceInfo:
        """
        Auto-select best available device.

        Priority: CUDA > MPS > CPU
        """
        self.logger.info("Auto-detecting best available device...")

        # Try CUDA first (Ubuntu/Linux with NVIDIA GPU)
        if torch.cuda.is_available():
            self.logger.info("CUDA detected, using GPU")
            return self._select_cuda()

        # Try MPS (Mac M1/M2/M3)
        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            self.logger.info("MPS detected, using Apple Silicon GPU")
            return self._select_mps()

        # Fallback to CPU
        self.logger.info("No GPU detected, falling back to CPU")
        return self._select_cpu()

    def _select_cuda(self) -> DeviceInfo:
        """Select CUDA device (NVIDIA GPU)."""
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA not available. Install CUDA toolkit and PyTorch with CUDA support, "
                "or use --device cpu"
            )

        device = torch.device("cuda:0")
        gpu_name = torch.cuda.get_device_name(0)
        memory_gb = torch.cuda.get_device_properties(0).total_memory / 1e9

        self.logger.info(f"Selected CUDA device: {gpu_name} ({memory_gb:.1f} GB)")

        return DeviceInfo(
            device=device,
            dtype=torch.float16,  # Use FP16 on CUDA for efficiency
            device_name=f"CUDA ({gpu_name})",
            memory_gb=memory_gb
        )

    def _select_mps(self) -> DeviceInfo:
        """Select MPS device (Apple Silicon GPU)."""
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS not available. Requires Mac with Apple Silicon (M1/M2/M3). "
                "Use --device cpu for Intel Macs."
            )

        if not torch.backends.mps.is_built():
            raise RuntimeError(
                "MPS not built in this PyTorch installation. "
                "Reinstall PyTorch with MPS support."
            )

        processor = platform.processor() or "Apple Silicon"

        self.logger.info(f"Selected MPS device: {processor}")

        return DeviceInfo(
            device=torch.device("mps"),
            dtype=torch.float32,  # Use FP32 on MPS - FP16 causes "out of range integral type conversion" errors with Whisper embeddings
            device_name=f"MPS (Apple {processor})"
        )

    def _select_cpu(self) -> DeviceInfo:
        """Select CPU device."""
        cpu_info = platform.processor() or "CPU"

        self.logger.info(f"Selected CPU device: {cpu_info}")

        return DeviceInfo(
            device=torch.device("cpu"),
            dtype=torch.float32,  # Use FP32 on CPU for stability
            device_name=f"CPU ({cpu_info})"
        )

    def print_info(self):
        """Print device information to console."""
        info = self.get_device_info()

        console.print(f"\n[bold cyan]Device Configuration[/bold cyan]")
        console.print(f"  Device: [green]{info.device_name}[/green]")
        console.print(f"  torch.device: {info.device}")
        console.print(f"  dtype: {info.dtype}")

        if info.memory_gb:
            console.print(f"  GPU Memory: {info.memory_gb:.1f} GB")

        # Print PyTorch version
        console.print(f"  PyTorch: {torch.__version__}")

        # Print CUDA version if available
        if torch.cuda.is_available():
            console.print(f"  CUDA: {torch.version.cuda}")

        console.print()

    def optimize_memory(self):
        """Optimize memory usage for the selected device."""
        device = self.get_device()

        if device.type == "cuda":
            # Clear CUDA cache
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            self.logger.debug("Cleared CUDA cache")

        elif device.type == "mps":
            # MPS memory management - aggressive clearing for M1/M2/M3
            try:
                # Synchronize to ensure all operations complete
                torch.mps.synchronize()
                # Empty the MPS cache
                torch.mps.empty_cache()
                self.logger.debug("Cleared MPS cache")
            except AttributeError:
                pass  # Older PyTorch versions

            # Force Python garbage collection for MPS
            import gc
            gc.collect()

    def get_memory_usage(self) -> Optional[dict]:
        """
        Get current memory usage for GPU devices.

        Returns:
            Dictionary with memory stats or None for CPU
        """
        device = self.get_device()

        if device.type == "cuda":
            return {
                "allocated": torch.cuda.memory_allocated() / 1e9,
                "reserved": torch.cuda.memory_reserved() / 1e9,
                "max_allocated": torch.cuda.max_memory_allocated() / 1e9
            }

        return None

    @staticmethod
    def is_cuda_available() -> bool:
        """Check if CUDA is available."""
        return torch.cuda.is_available()

    @staticmethod
    def is_mps_available() -> bool:
        """Check if MPS is available."""
        return (
            torch.backends.mps.is_available() and
            torch.backends.mps.is_built()
        )

    @staticmethod
    def get_available_devices() -> list:
        """Get list of available devices."""
        devices = ["cpu"]

        if torch.cuda.is_available():
            devices.append("cuda")

        if torch.backends.mps.is_available() and torch.backends.mps.is_built():
            devices.append("mps")

        return devices
