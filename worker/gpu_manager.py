"""
GPU resource management for concurrent processing.
"""

import gc
import logging
import threading
import time
from dataclasses import dataclass
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class GPUStatus:
    """GPU status information."""

    device_id: int
    device_name: str
    total_memory_gb: float
    used_memory_gb: float
    available_memory_gb: float
    in_use: bool
    current_job_id: Optional[str]


class GPUManager:
    """
    Manages GPU resources for concurrent processing.

    For the Sales-AI-Assistant:
    - Each job requires ~6GB GPU memory (4.5GB models + processing overhead)
    - Recommended: 1 job per worker for stability
    """

    REQUIRED_MEMORY_GB = 6.0  # Minimum memory per job

    def __init__(self, device_id: int = 0):
        self.device_id = device_id
        self.lock = threading.Lock()
        self.current_job: Optional[str] = None
        self._device_type = self._detect_device()

    def _detect_device(self) -> str:
        """Detect available compute device."""
        try:
            import torch

            if torch.cuda.is_available():
                return "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                return "mps"
        except ImportError:
            pass
        return "cpu"

    def acquire(self, job_id: str, timeout: float = 600) -> bool:
        """
        Acquire GPU for a job. Blocks until GPU is available.

        Args:
            job_id: Job identifier
            timeout: Maximum wait time in seconds

        Returns:
            True if acquired, False if timeout
        """
        start_time = time.time()

        while True:
            with self.lock:
                if self.current_job is None:
                    if self._has_sufficient_memory():
                        self.current_job = job_id
                        logger.info(f"GPU acquired for job {job_id}")
                        return True

            if time.time() - start_time > timeout:
                logger.warning(f"Timeout waiting for GPU for job {job_id}")
                return False

            time.sleep(1)

    def release(self, job_id: str):
        """Release GPU after job completion."""
        with self.lock:
            if self.current_job == job_id:
                self.current_job = None
                self._cleanup_memory()
                logger.info(f"GPU released for job {job_id}")

    def _has_sufficient_memory(self) -> bool:
        """Check if GPU has enough available memory."""
        if self._device_type == "cpu":
            return True

        try:
            import torch

            if self._device_type == "cuda":
                torch.cuda.synchronize(self.device_id)
                free_memory = torch.cuda.mem_get_info(self.device_id)[0] / 1e9
                return free_memory >= self.REQUIRED_MEMORY_GB
            elif self._device_type == "mps":
                # MPS doesn't have memory query, assume available
                return True
        except Exception as e:
            logger.warning(f"Error checking GPU memory: {e}")

        return True

    def _cleanup_memory(self):
        """Clean up GPU memory after job."""
        gc.collect()

        try:
            import torch

            if self._device_type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.synchronize(self.device_id)
            elif self._device_type == "mps":
                try:
                    torch.mps.empty_cache()
                    torch.mps.synchronize()
                except AttributeError:
                    pass
        except Exception as e:
            logger.warning(f"Error cleaning up GPU memory: {e}")

    def get_status(self) -> GPUStatus:
        """Get current GPU status."""
        try:
            import torch

            if self._device_type == "cuda":
                props = torch.cuda.get_device_properties(self.device_id)
                free, total = torch.cuda.mem_get_info(self.device_id)
                used = (total - free) / 1e9

                return GPUStatus(
                    device_id=self.device_id,
                    device_name=props.name,
                    total_memory_gb=props.total_memory / 1e9,
                    used_memory_gb=used,
                    available_memory_gb=free / 1e9,
                    in_use=self.current_job is not None,
                    current_job_id=self.current_job,
                )
            elif self._device_type == "mps":
                return GPUStatus(
                    device_id=0,
                    device_name="Apple MPS",
                    total_memory_gb=0,  # Unknown for MPS
                    used_memory_gb=0,
                    available_memory_gb=0,
                    in_use=self.current_job is not None,
                    current_job_id=self.current_job,
                )
        except Exception:
            pass

        return GPUStatus(
            device_id=-1,
            device_name="CPU",
            total_memory_gb=0,
            used_memory_gb=0,
            available_memory_gb=0,
            in_use=self.current_job is not None,
            current_job_id=self.current_job,
        )


# Global GPU manager instance
gpu_manager = GPUManager()
