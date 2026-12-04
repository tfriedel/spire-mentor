"""Preserve CuPy's FP32 reduction and rounding, fuse the following pointwise operations."""

import cupy as cp
import numpy as np
import peak_packed as model

standard = model.base.norm
definition = "float v = __fmul_rn(__fmul_rn(x, __fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(mean,epsilon)))), scale);"
finish_float = cp.ElementwiseKernel(
    "float32 x, float32 mean, float32 scale, float32 epsilon",
    "float32 y",
    definition + " y=v;",
    "spire_norm_finish_float",
)
finish_half = cp.ElementwiseKernel(
    "float32 x, float32 mean, float32 scale, float32 epsilon",
    "float16 y",
    definition + " y=v;",
    "spire_norm_finish_half",
)


def normalize(x, w):
    mean = (x * x).mean(axis=-1, keepdims=True)
    fn = (
        finish_float
        if w.data.ptr == model.weights["norm.weight"].data.ptr
        else finish_half
    )
    return fn(x, mean, w, np.float32(model.layout["rmsnorm_eps"]))
