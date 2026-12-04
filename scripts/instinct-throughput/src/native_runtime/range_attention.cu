#include "cutlass/cutlass.h"
#include "kernel_forward.h"
#include <cuda_runtime.h>
using Half = cutlass::half_t;
template<int Tile>
int run(Half* q,Half* k,Half* v,Half* out,int* qs,int* ks,int maxq,int maxk,int groups,
        int heads,int qstride,int kvstride,cudaStream_t stream) {
    using A=AttentionKernel<Half,cutlass::arch::Sm80,true,Tile,64,64,false,false>;
    typename A::Params p{};
    p.query_ptr=q;p.key_ptr=k;p.value_ptr=v;p.output_ptr=out;p.seqstart_q_ptr=qs;p.seqstart_k_ptr=ks;
    p.scale=0.125f;p.num_heads=heads;p.num_batches=groups;p.head_dim=64;p.head_dim_value=64;
    p.num_queries=maxq;p.num_keys=maxk;p.num_keys_absolute=maxk;
    p.q_strideH=p.k_strideH=p.v_strideH=64;p.q_strideM=qstride;p.k_strideM=p.v_strideM=kvstride;p.o_strideM=64*heads;
    auto kernel=attention_kernel_batched_impl<A>;constexpr int smem=sizeof(typename A::SharedStorage);
    if(smem>48*1024){auto e=cudaFuncSetAttribute(kernel,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);if(e!=cudaSuccess)return int(e);}
    kernel<<<p.getBlocksGrid(),p.getThreadsGrid(),smem,stream>>>(p);
    return int(cudaGetLastError());
}
extern "C" __declspec(dllexport) int spire_attention(int tile,Half* q,Half* k,Half* v,Half* out,
  int* qs,int* ks,int maxq,int maxk,int groups,int heads,int qstride,int kvstride,cudaStream_t stream){
   if(tile==32)return run<32>(q,k,v,out,qs,ks,maxq,maxk,groups,heads,qstride,kvstride,stream);
   return run<64>(q,k,v,out,qs,ks,maxq,maxk,groups,heads,qstride,kvstride,stream);
}
