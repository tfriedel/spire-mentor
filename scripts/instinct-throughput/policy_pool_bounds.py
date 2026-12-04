"""Compute the first/last matching pool entry once per token before its embedding."""

import cupy as cp
import numpy as np
import policy_streamlined as fast

LOCATE = r"""
__device__ int little_u16(const unsigned char* ptr) {return ptr[0]+256*ptr[1];}
extern "C" __global__ void locate(const unsigned char* packet,const int* meta,
                                 const int2* tokens,int2* ranges) {
    const int row=blockIdx.x, lane=threadIdx.x;
    const int* m=meta+9*row;
    const int begin=m[7],end=m[8],p=m[6];
    for(int t=begin+lane;t<end;t+=blockDim.x) ranges[t]=make_int2(p,-1);
    __syncthreads();
    for(int j=lane;j<p;j+=blockDim.x){
        int token=little_u16(packet+m[3]+2*j);
        int lo=begin,hi=end;
        while(lo<hi){
            int mid=(lo+hi)>>1;
            if(tokens[mid].y<token)lo=mid+1;else hi=mid;
        }
        if(lo<end && tokens[lo].y==token) {
            atomicMin(&ranges[lo].x,j); atomicMax(&ranges[lo].y,j);
        }
    }
}"""
_locate = cp.RawKernel(LOCATE, "locate")
_source = fast.half_embedding.code.replace(
    "int d,int nc,int nf,int np,int ns,int maincol)",
    "int d,int nc,int nf,int np,int ns,int maincol,const int2 *range)",
)
assert _source.count("for(int j=0;j<m[6];j++)") == 2
_source = _source.replace(
    "for(int j=0;j<m[6];j++)", "for(int j=range[t].x;j<=range[t].y;j++)"
)
_gather = cp.RawKernel(_source, "gather")


def half_embedding(grid, block, args, *, gather=None):
    packet, meta, tokens = args[:3]
    ranges = cp.empty(tokens.shape, np.int32)
    _locate((len(meta),), (128,), (packet, meta, tokens, ranges))
    (gather if gather is not None else _gather)(grid, block, (*args, ranges))


bias_silu_half = fast.bias_silu_half
residual_bias = fast.residual_bias
swiglu_half = fast.swiglu_half
