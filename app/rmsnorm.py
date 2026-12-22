"""Optional Windows x64 inference kernel. PyTorch owns all buffers."""
import ctypes as ct
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch

DLL = Path(__file__).resolve().parents[1] / "build" / "inferx_rms.dll"
_kernel = ContextVar("rms_kernel", default=None)


@contextmanager
def native_rms(path=DLL):
    """Explicit opt-in. A missing or incompatible build must be visible."""
    fn = ct.CDLL(str(Path(path).resolve())).inferx_rms_v1
    fn.argtypes = [ct.c_void_p] * 3 + [ct.c_size_t] * 2 + [ct.c_float]
    fn.restype = ct.c_int
    token = _kernel.set(fn)
    try:
        yield fn
    finally:
        _kernel.reset(token)


def rms_norm(x, weight, eps):
    """Normalize each token across its features using Qwen's learned scales."""
    fn = _kernel.get()
    if (fn is not None and torch.is_inference_mode_enabled()
            and x.ndim and x.numel() and weight.shape == (x.size(-1),)
            and all(type(t) is torch.Tensor or type(t) is torch.nn.Parameter
                    for t in (x, weight))
            and all(t.device.type == "cpu" and t.dtype == torch.float32
                    and t.is_contiguous() and not t.is_neg() for t in (x, weight))):
        out = torch.empty_like(x)
        width = x.size(-1)
        if fn(x.data_ptr(), weight.data_ptr(), out.data_ptr(),
              x.numel() // width, width, eps):
            raise ValueError("Invalid native RMSNorm arguments")
        return out

    values = x.float()
    mean_square = values.square().mean(dim=-1, keepdim=True)
    inverse_rms = torch.rsqrt(mean_square + eps)
    normalized = values * inverse_rms
    return normalized.to(x.dtype) * weight
