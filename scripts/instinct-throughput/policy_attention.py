"""Map an attention head to a subwarp while preserving the baseline reduction tree."""

import cupy as cp

SOURCE = r"""
#ifndef LANES
#define LANES 16
#endif
extern "C" __global__ void subwarp_attn(const float* qkv,const int2* map,const int* meta,
                                        const int* queries,int gather,float* output,int nqueries) {
    constexpr int fragments=32/LANES;
    int tid=threadIdx.x;
    int oi=(blockIdx.x*blockDim.x+tid)/(4*LANES);
    if(oi>=nqueries)return;
    int qi=gather?queries[oi]:oi;
    int head=(tid/LANES)%4, lane=tid%LANES;
    unsigned mask=(0xffffffffu >> (32-LANES))<<((tid%32)/LANES*LANES);
    const int *bounds=meta+map[qi].x*9;
    const float *q=qkv+qi*768+head*64+lane;
    float qlo[fragments],qhi[fragments],vlo[fragments],vhi[fragments];
    #pragma unroll
    for(int k=0;k<fragments;k++) {qlo[k]=q[k*LANES];qhi[k]=q[32+k*LANES];vlo[k]=0;vhi[k]=0;}
    float denom=0, maximum=-1.e30f;
    for(int t=bounds[7];t<bounds[8];t++) {
        const float *key=qkv+t*768+256+head*64+lane;
        float terms[fragments];
        #pragma unroll
        for(int k=0;k<fragments;k++) terms[k]=qlo[k]*key[k*LANES]+qhi[k]*key[32+k*LANES];
        #pragma unroll
        for(int stride=fragments/2;stride>0;stride/=2)
            for(int k=0;k<stride;k++)terms[k]+=terms[k+stride];
        float p=terms[0];
        #pragma unroll
        for(int delta=LANES/2;delta;delta/=2)p+=__shfl_down_sync(mask,p,delta,LANES);
        p=__shfl_sync(mask,p,0,LANES)*0.125f;
#if ONE_EXP
        float e=__expf(-fabsf(maximum-p));
        float a=p>maximum?e:1.f,b=p>maximum?1.f:e;
        maximum=fmaxf(maximum,p);
#else
        float next=fmaxf(maximum,p), a=__expf(maximum-next), b=__expf(p-next);
        maximum=next;
#endif
        #pragma unroll
        for(int k=0;k<fragments;k++){
            vlo[k]=vlo[k]*a+b*key[256+k*LANES];vhi[k]=vhi[k]*a+b*key[288+k*LANES];
        }
        denom=denom*a+b;
    }
    float *out=output+oi*256+head*64+lane;
    #pragma unroll
    for(int k=0;k<fragments;k++){out[k*LANES]=vlo[k]/denom;out[32+k*LANES]=vhi[k]/denom;}
}"""


def build(lanes, one_exp, threads=128):
    import numpy as np

    kernel = cp.RawKernel(
        SOURCE,
        "subwarp_attn",
        options=(f"-DLANES={lanes}", f"-DONE_EXP={int(one_exp)}"),
    )

    def run(grid, block, args):
        count = grid[0]
        kernel(
            ((count * 4 * lanes + threads - 1) // threads,),
            (threads,),
            (*args, np.int32(count)),
        )

    return run
