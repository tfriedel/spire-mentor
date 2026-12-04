"""Emit already-required half intermediates in their producer kernel."""

import cupy as cp
import peak_packed as model

source = model.packet_embeddings.code
for before, after in [
    ("float*x,float*stem,", "float*x,half*stem,"),
    (
        "stem[t*(nf+np)+col]=copysignf(log1pf(fabsf(v)),v);",
        "stem[t*(nf+np)+col]=__float2half_rn(copysignf(log1pf(fabsf(v)),v));",
    ),
]:
    if source.count(before) != 1:
        raise ValueError("Unexpected upstream embedding kernel")
    source = source.replace(before, after)
half_embedding = cp.RawKernel(source, "gather")
bias_silu_half = cp.ElementwiseKernel(
    "float32 x,float32 bias",
    "float16 y",
    "float z=__fadd_rn(x,bias); y=z/(1.0f+expf(-z));",
    "spire_bias_silu_half",
)
swiglu_half = cp.ElementwiseKernel(
    "float32 x,float32 v", "float16 y", "y=(x/(1.0f+expf(-x)))*v;", "spire_swiglu_half"
)
residual_bias = cp.ElementwiseKernel(
    "float32 x,float32 update,float32 bias",
    "float32 y",
    "y=__fadd_rn(x,__fadd_rn(update,bias));",
    "spire_residual_bias",
)
