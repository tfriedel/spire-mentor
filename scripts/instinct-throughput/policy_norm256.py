"""Exact 256-channel RMS normalization for the pinned CuPy/CUB build on this GPU.

CUB Policy600 puts one input in each of 256 threads, combines neighbors at
increasing shuffle offsets, then adds the eight warp sums in order.
"""

import os
import numpy as np
import cupy as cp
import peak_packed as policy
from policy_exact import normalize as fallback

_SOURCE = r"""
#include <cuda_fp16.h>
extern "C" __global__ void norm256(float* x,const float* update,const float* scale,
                                   void* out,float eps,int add_residual,int half_result) {
    const int c=threadIdx.x, i=blockIdx.x*256+c;
    float value=x[i];
    if(add_residual) { value=__fadd_rn(value,update[i]); x[i]=value; }
    float sum=__fmul_rn(value,value);
    #pragma unroll
    for(int offset=1;offset<32;offset*=2)
        sum=__fadd_rn(sum,__shfl_down_sync(0xffffffffu,sum,offset));
    __shared__ float warp_sum[8], inv;
    if((c&31)==0)warp_sum[c>>5]=sum;
    __syncthreads();
    if(c==0) {
        float total=warp_sum[0];
        #pragma unroll
        for(int w=1;w<8;w++)total=__fadd_rn(total,warp_sum[w]);
        inv=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(total*0.00390625f,eps)));
    }
    __syncthreads();
    float y=__fmul_rn(__fmul_rn(value,inv),scale[c]);
    if(half_result)((half*)out)[i]=__float2half_rn(y);
    else ((float*)out)[i]=y;
}
"""
_kernel = cp.RawKernel(_SOURCE, "norm256")
_accelerators = os.environ.get("CUPY_ACCELERATORS", "cub").strip().lower().split(",")
_matched_reduction = (
    cp.__version__ == "13.6.0"
    and _accelerators[0] == "cub"
    and cp.cuda.Device().compute_capability == "86"
)


def _apply(x, update, weight):
    if (
        not _matched_reduction
        or x.ndim != 2
        or x.shape[1] != 256
        or x.dtype != cp.float32
        or not x.flags.c_contiguous
        or weight.dtype != cp.float32
        or x.shape[0] < 8
    ):
        if update is not None:
            x += update
        return fallback(x, weight)
    is_half = weight.data.ptr != policy.weights["norm.weight"].data.ptr
    result = cp.empty(x.shape, dtype=cp.float16 if is_half else cp.float32)
    _kernel(
        (x.shape[0],),
        (256,),
        (
            x,
            x if update is None else update,
            weight,
            result,
            np.float32(policy.layout["rmsnorm_eps"]),
            np.int32(update is not None),
            np.int32(is_half),
        ),
    )
    return result


def normalize(x, weight):
    return _apply(x, None, weight)


def add_and_normalize(x, update, weight):
    return _apply(x, update, weight)
