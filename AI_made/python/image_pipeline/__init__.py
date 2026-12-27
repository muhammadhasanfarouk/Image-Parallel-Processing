"""PyTorch wrapper for the C image-processing shared library."""

import ctypes
import os
from pathlib import Path

import torch


def _load_library():
    configured = os.environ.get("IMAGE_PROCESSING_LIBRARY")
    candidates = [Path(configured)] if configured else []
    candidates.append(
        Path(__file__).resolve().parents[2] / "build" / "libimage_processing.so"
    )
    for candidate in candidates:
        if candidate.is_file():
            library = ctypes.CDLL(str(candidate))
            function = library.image_process_pipeline
            byte_pointer = ctypes.POINTER(ctypes.c_uint8)
            function.argtypes = [
                byte_pointer,
                byte_pointer,
                byte_pointer,
                ctypes.c_size_t,
                ctypes.c_size_t,
                ctypes.c_uint,
                ctypes.c_uint,
            ]
            function.restype = ctypes.c_int
            return function
    raise FileNotFoundError(
        "C image library not found; build it or set IMAGE_PROCESSING_LIBRARY"
    )


def process_pipeline(
    first: torch.Tensor,
    second: torch.Tensor,
    rgb_increase: int = 20,
    gray_increase: int = 10,
) -> torch.Tensor:
    """Run the C pipeline on two CPU uint8 HxWx3 tensors; return a CPU HxW tensor."""
    if not isinstance(first, torch.Tensor) or not isinstance(second, torch.Tensor):
        raise TypeError("inputs must be torch.Tensor instances")
    if first.device.type != "cpu" or second.device.type != "cpu":
        raise ValueError("the ctypes interface accepts CPU tensors only")
    if first.dtype != torch.uint8 or second.dtype != torch.uint8:
        raise TypeError("inputs must have dtype torch.uint8")
    if first.ndim != 3 or first.shape[-1] != 3 or first.shape != second.shape:
        raise ValueError("inputs must have matching HxWx3 shapes")
    if not isinstance(rgb_increase, int) or not isinstance(gray_increase, int):
        raise TypeError("brightness amounts must be integers")
    if not 0 <= rgb_increase <= 255 or not 0 <= gray_increase <= 255:
        raise ValueError("brightness amounts must be integers from 0 to 255")
    if first.shape[0] == 0 or first.shape[1] == 0:
        raise ValueError("image dimensions must be nonzero")

    first = first.contiguous()
    second = second.contiguous()
    output = torch.empty(first.shape[:2], dtype=torch.uint8)
    pointer_type = ctypes.POINTER(ctypes.c_uint8)

    def pointer(tensor):
        return ctypes.cast(tensor.data_ptr(), pointer_type)

    status = _load_library()(
        pointer(first),
        pointer(second),
        pointer(output),
        first.shape[1],
        first.shape[0],
        rgb_increase,
        gray_increase,
    )
    if status != 0:
        raise RuntimeError(f"C image pipeline failed with status {status}")
    return output


__all__ = ["process_pipeline"]
