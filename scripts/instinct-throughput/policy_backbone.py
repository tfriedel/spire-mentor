"""Ragged full-policy encoder for the RTX 3060 Laptop throughput profile."""
import ctypes as ct
from pathlib import Path

import cupy as cp
import numpy as np
from cupy.cuda import cublas

import peak_packed as model
from policy_norm256 import add_and_normalize, normalize

_ROOT = Path(__file__).resolve().parent
_warp_rms = cp.RawKernel((_ROOT / "src/native_runtime/warp_rms.cu").read_text(), "warp_rms")


def _rms(x, weight, update=None, bias=None):
    if len(x) < 8 or x.shape[1] != 256 or not x.flags.c_contiguous:
        if bias is not None:
            model.extra_math.residual_bias(x, update, bias, x)
            return normalize(x, weight)
        return normalize(x, weight) if update is None else add_and_normalize(x, update, weight)
    half = weight.data.ptr != model.weights["norm.weight"].data.ptr
    result = cp.empty(x.shape, dtype=cp.float16 if half else cp.float32)
    _warp_rms(
        ((len(x) + 3) // 4,), (128,),
        (x, update if update is not None else x, bias if bias is not None else weight,
         weight, result, np.int32(len(x)), np.float32(model.layout["rmsnorm_eps"]),
         np.int32(update is not None), np.int32(bias is not None), np.int32(half)),
    )
    return result


def _gemm(activation, weight, output, *, add=False):
    key = (weight.data.ptr, weight.shape)
    if key not in model.fp16:
        model.fp16[key] = cp.ascontiguousarray(weight, dtype=cp.float16)
    w = model.fp16[key]
    x = cp.ascontiguousarray(activation, dtype=cp.float16)
    n, k = weight.shape
    beta = model.alpha if add else model.beta
    cublas.gemmEx(cp.cuda.device.get_cublas_handle(), 1, 0, n, len(x), k,
                  model.alpha.ctypes.data, w.data.ptr, 2, k, x.data.ptr, 2, k,
                  beta.ctypes.data, output.data.ptr, 2 if output.dtype == cp.float16 else 0, n,
                  cublas.CUBLAS_COMPUTE_32F, cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP)


def load_encoder(projection=None):
    if cp.cuda.Device().compute_capability != "86":
        return None
    lib = ct.CDLL(str(_ROOT / "spire_attention.dll"))
    kernel = lib.spire_attention
    kernel.argtypes = [ct.c_int] + [ct.c_void_p] * 6 + [ct.c_int] * 6 + [ct.c_void_p]
    kernel.restype = ct.c_int

    def encode(x, stem, meta, m, token_map, actions, fast, mixed, gate):
        if not mixed or not fast or x.shape[1] != 256:
            return model._encode_tokens(x, stem, meta, m, token_map, actions, fast, mixed, gate)
        weights = model.weights
        offsets = cp.asarray(np.r_[meta[:, 7], np.int32(len(x))].astype(np.int32, copy=False))
        max_length = int(np.max(meta[:, 8] - meta[:, 7]))
        queries = cp.asarray(np.concatenate((meta[:, 7], actions)))
        if projection is None:
            hidden = fast.bias_silu_half(model.mm(stem, weights["num.inp.weight"], True), weights["num.inp.bias"])
            normed = _rms(x, model.blocks[0]["n1.weight"], model.mm(hidden, weights["num.out.weight"], True),
                          weights["num.out.bias"])
        else:
            projection.input_projection(x, stem)
            normed = _rms(x, model.blocks[0]["n1.weight"])
        for i, block in enumerate(model.blocks):
            last = i == len(model.blocks) - 1
            if last:
                qkv = model.mm(normed, block["qkv.weight"], True)
                x = x[queries]
                attention = cp.empty_like(x)
                model.ragged_attn((len(x),), (32, 4), (qkv, token_map, m, queries, np.int32(1), attention))
            else:
                qkv = cp.empty((len(x), 768), dtype=cp.float16)
                _gemm(normed, block["qkv.weight"], qkv)
                attention = cp.empty((len(x), 256), dtype=cp.float16)
                ptr = qkv.data.ptr
                status = kernel(32, ptr, ptr + 512, ptr + 1024, attention.data.ptr,
                                offsets.data.ptr, offsets.data.ptr, max_length, max_length, len(meta),
                                4, 768, 768, cp.cuda.get_current_stream().ptr)
                if status:
                    raise RuntimeError(f"packed attention kernel failed ({status})")
            if projection is None:
                _gemm(attention, block["out.weight"], x, add=True)
                normed = _rms(x, block["n2.weight"])
            else:
                normed = projection.add_and_normalize(x, attention, block["out.weight"], block["n2.weight"])
            gated = gate(normed, block["gate"]) if gate else None
            if gated is None:
                ff = model.mm(normed, block["gate"], True)
                gated = fast.swiglu_half(*cp.split(ff, 2, axis=-1))
            scale = weights["norm.weight"] if last else model.blocks[i+1]["n1.weight"]
            if projection is None:
                _gemm(gated, block["w2.weight"], x, add=True)
                normed = _rms(x, scale)
            else:
                normed = projection.add_and_normalize(x, gated, block["w2.weight"], scale)
        return normed
    return encode
