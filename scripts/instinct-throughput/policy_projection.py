"""Fused numeric projection and 256-channel residual normalization on SM86."""
import ctypes as ct
from pathlib import Path

import cupy as cp
import numpy as np

import peak_packed as model
import policy_pool_bounds as bounds
import policy_sparse as sparse

ROOT = Path(__file__).resolve().parent
PTR = ct.c_void_p
INT = ct.c_int


class Projection:
    stem_width = 264

    def __init__(self):
        self.fused = ct.CDLL(str(ROOT / "spire_numeric.dll"))
        self.finish = ct.CDLL(str(ROOT / "spire_gemm_norm.dll"))
        self.fused.num_layer.argtypes = [INT] * 4 + [PTR] * 5
        self.finish.spire_gemm_rms.argtypes = [INT] * 3 + [PTR] * 5 + [ct.c_float, INT, PTR]
        w = model.weights
        self.w_in = cp.zeros((512, self.stem_width), dtype=cp.float16)
        self.w_in[:, :258] = w["num.inp.weight"]
        self.w_out = cp.ascontiguousarray(w["num.out.weight"], dtype=cp.float16)
        prior = w["prior"]
        self.lut = cp.empty(65536, dtype=cp.float16)
        self.log_prior = cp.empty_like(prior, dtype=cp.float16)
        lut = cp.RawKernel(r"""
        #include <cuda_fp16.h>
        extern "C" __global__ void build_table(half* all,const float* p,half* lp,int n){
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            if(i<65536){float x=__half2float(__ushort_as_half(i));all[i]=__float2half_rn(copysignf(log1pf(fabsf(x)),x));}
            if(i<n){float x=p[i];lp[i]=__float2half_rn(copysignf(log1pf(fabsf(x)),x));}
        }""","build_table")
        lut(((max(65536, prior.size)+255)//256,), (256,),
            (self.lut, prior, self.log_prior, np.int32(prior.size)))
        src = sparse._gather.code
        src = src.replace("stem[t*(nf+np)+col]", "stem[t*264+col]")
        anchor = " if(col<nf+np) {"
        if src.count(anchor) != 1:
            raise RuntimeError("unexpected numeric embedding layout")
        src = src.replace(anchor, " if(col>=nf+np && col<264)stem[t*264+col]=__float2half_rn(0.f);\n"+anchor)
        src = src.replace("const int2 *range)", "const int2 *range,const half* log_values,const half* log_prior)")
        a = src.index("if (col < nf) {")
        b = src.index("else {int k=col-nf;", a)
        src = src[:a] + """
        if(col<nf) {
            const unsigned char* tab=packet+m[2];const unsigned char* entry=tab+orig*6;
            unsigned mask=u16(entry+4),bit=1u<<(col/16),bits=0;
            if(mask&bit){
                unsigned offset=u16(entry)|((unsigned)u16(entry+2)<<16);
                bits=u16(tab+offset+32*__popc(mask&(bit-1))+2*(col%16));
            }
            stem[t*264+col]=log_values[bits];return;
        }
        """ + src[b:]
        src = src.replace("else {int k=col-nf;", "else {int k=col-nf;if(range[t].y<0){stem[t*264+col]=log_prior[u16(c+2*maincol)*np+k];return;}")
        self.gather_kernel = cp.RawKernel(src, "gather")

    def __call__(self, grid, block, args):
        packet, meta, tokens = args[:3]
        ranges = cp.empty(tokens.shape, dtype=cp.int32)
        bounds._locate((len(meta),), (128,), (packet, meta, tokens, ranges))
        self.gather_kernel(grid, block, (*args, ranges, self.lut, self.log_prior))

    def input_projection(self, x, stem):
        if len(x) < 128:
            w = model.weights
            hidden = model.extra_math.bias_silu_half(
                model.mm(stem[:, :258], w["num.inp.weight"], True), w["num.inp.bias"]
            )
            model.extra_math.residual_bias(x, model.mm(hidden, w["num.out.weight"], True),
                                           w["num.out.bias"], x)
            return
        h = cp.empty((len(x), 512), dtype=cp.float16)
        st = cp.cuda.get_current_stream().ptr
        w = model.weights
        status = self.fused.num_layer(0, 0, len(x), self.stem_width, stem.data.ptr, self.w_in.data.ptr,
                                      w["num.inp.bias"].data.ptr, h.data.ptr, st)
        if not status:
            status = self.fused.num_layer(1, 0, len(x), 512, h.data.ptr, self.w_out.data.ptr,
                                          w["num.out.bias"].data.ptr, x.data.ptr, st)
        if status:
            raise RuntimeError(f"numeric projection failed with status {status}")

    def add_and_normalize(self, x, activation, weight, scale):
        if len(x) < 128:
            from policy_backbone import _gemm, _rms

            _gemm(activation, weight, x, add=True)
            return _rms(x, scale)
        key = (weight.data.ptr, weight.shape)
        if key not in model.fp16:
            model.fp16[key] = cp.ascontiguousarray(weight, dtype=cp.float16)
        z = cp.ascontiguousarray(activation, dtype=cp.float16)
        half = scale.data.ptr != model.weights["norm.weight"].data.ptr
        out = cp.empty(x.shape, dtype=cp.float16 if half else cp.float32)
        status = self.finish.spire_gemm_rms(
            3, len(x), z.shape[1], z.data.ptr, model.fp16[key].data.ptr, x.data.ptr,
            scale.data.ptr, out.data.ptr, float(model.layout["rmsnorm_eps"]), int(half),
            cp.cuda.get_current_stream().ptr,
        )
        if status:
            raise RuntimeError(f"residual matrix multiplication failed with status {status}")
        return out
