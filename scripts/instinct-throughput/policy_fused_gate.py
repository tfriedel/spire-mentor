"""FP32-accumulating Tensor Core SwiGLU for the fixed Ironclad FFN on SM86."""
import ctypes as ct
from pathlib import Path

import cupy as cp
import peak_packed as policy


def load_gate():
    if cp.cuda.Device().compute_capability != "86":
        return None
    library = ct.CDLL(str(Path(__file__).with_name("spire_gate.dll")))
    gate = library.gate
    gate.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 4
    gate.restype = ct.c_int

    def run(activation, weight):
        rows = activation.shape[0]
        if (rows < 128 or activation.ndim != 2 or activation.shape[1] != 256
                or activation.dtype != cp.float16 or not activation.flags.c_contiguous
                or weight.shape != (1408, 256)):
            return None
        key = (weight.data.ptr, weight.shape)
        if key not in policy.fp16:
            policy.fp16[key] = cp.ascontiguousarray(weight, dtype=cp.float16)
        out = cp.empty((rows, 704), cp.float16)
        status = gate(0, rows, activation.data.ptr, policy.fp16[key].data.ptr,
                      out.data.ptr, cp.cuda.get_current_stream().ptr)
        if status:
            raise RuntimeError(f"fused SwiGLU kernel failed with CUTLASS status {status}")
        return out

    return run
