"""
HalluGuard-RAG — GPU / Device Utilities
=========================================
Centralized device detection, diagnostics, and memory management.
Provides helpers used across all pipeline stages to ensure consistent
GPU utilisation when a CUDA (or MPS) device is available.
"""

from __future__ import annotations

import torch
from loguru import logger


def get_device(override: str | None = None) -> torch.device:
    """
    Return the best available ``torch.device``.

    Priority: *override* → ``DEVICE`` env var (via config) → CUDA → MPS → CPU.

    Parameters
    ----------
    override : str, optional
        Force a specific device string (e.g. ``"cuda:1"``).
    """
    from src.config import settings

    raw = override or settings.models.device
    return torch.device(raw)


def log_device_diagnostics() -> None:
    """
    Log a concise summary of the compute environment at startup.

    Includes: selected device, CUDA availability, GPU name, VRAM, and
    driver/CUDA toolkit versions.
    """
    from src.config import settings

    device = settings.models.device
    logger.info("╔══════════════════════════════════════════════╗")
    logger.info("║       HalluGuard-RAG  Device Summary        ║")
    logger.info("╠══════════════════════════════════════════════╣")
    logger.info("║  Selected device : {:<26s}║", device)

    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_total = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)
        vram_reserved = torch.cuda.memory_reserved(0) / (1024 ** 3)
        logger.info("║  GPU             : {:<26s}║", gpu_name)
        logger.info("║  VRAM total      : {:<26s}║", f"{vram_total:.1f} GB")
        logger.info("║  VRAM reserved   : {:<26s}║", f"{vram_reserved:.1f} GB")
        logger.info("║  CUDA version    : {:<26s}║", torch.version.cuda or "N/A")
        logger.info("║  cuDNN enabled   : {:<26s}║", str(torch.backends.cudnn.enabled))
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        logger.info("║  Backend         : {:<26s}║", "Apple MPS")
    else:
        logger.info("║  Backend         : {:<26s}║", "CPU only")

    logger.info("║  4-bit quant     : {:<26s}║", str(settings.models.use_4bit))
    logger.info("╚══════════════════════════════════════════════╝")


def optimal_dtype(device: str | torch.device | None = None) -> torch.dtype:
    """
    Return the best compute dtype for the given device.

    - CUDA → ``torch.float16``
    - MPS  → ``torch.float16``
    - CPU  → ``torch.float32``
    """
    from src.config import settings

    dev = str(device or settings.models.device)
    if "cuda" in dev:
        return torch.float16
    if "mps" in dev:
        return torch.float16
    return torch.float32


def clear_gpu_cache() -> None:
    """
    Free unreferenced GPU memory.

    Safe to call even when running on CPU (no-op in that case).
    """
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        logger.debug("GPU cache cleared")


def gpu_memory_summary() -> dict:
    """
    Return a dict of current GPU memory stats (MB).

    Returns an empty dict if CUDA is not available.
    """
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / (1024 ** 2), 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / (1024 ** 2), 1),
        "max_allocated_mb": round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1),
    }
