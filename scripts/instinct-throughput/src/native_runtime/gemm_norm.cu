#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/epilogue/thread/linear_combination.h"
#include "warp_rms.cu"
using H=cutlass::half_t;using R=cutlass::layout::RowMajor;using C=cutlass::layout::ColumnMajor;
template<class Ker,int M>
__global__ __launch_bounds__(Ker::kThreadCount) void gemm_with_norm(typename Ker::Params params,
    float4* x,const float4* scale,void* output,int mrows,float eps,bool half_result) {
    extern __shared__ __align__(16) unsigned char memory[];
    Ker gemm;gemm(params,*reinterpret_cast<typename Ker::SharedStorage*>(memory));
    // This block owns the full 256-channel output row; all its residual writes are visible here.
    __threadfence_block();__syncthreads();
    int tile=blockIdx.x*M,l=threadIdx.x&31,warp=threadIdx.x/32;
    int hirow=min(mrows,tile+M);
    for(int row=tile+warp;row<hirow;row+=blockDim.x/32){
        int i=row*64+l;
        float4 a=x[i],b=x[i+32];float lo=sum4(a),hi=sum4(b);
        #pragma unroll
        for(int step=1;step<8;step*=2){
            lo=__fadd_rn(lo,__shfl_down_sync(0xffffffffu,lo,step,8));
            hi=__fadd_rn(hi,__shfl_down_sync(0xffffffffu,hi,step,8));
        }
        float total=__shfl_sync(0xffffffffu,lo,0);
        #pragma unroll
        for(int q=1;q<4;q++)total+=__shfl_sync(0xffffffffu,lo,q*8);
        #pragma unroll
        for(int q=0;q<4;q++)total+=__shfl_sync(0xffffffffu,hi,q*8);
        float inv=0.f;if(!l)inv=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(total*(1.f/256),eps)));
        inv=__shfl_sync(0xffffffffu,inv,0);
        float4 y=scale4(a,scale[l],inv),z=scale4(b,scale[l+32],inv);
        if(half_result){half4(output,i,y);half4(output,i+32,z);}else{((float4*)output)[i]=y;((float4*)output)[i+32]=z;}
    }
}
template<int M,int WM,int WN,int Stages>
int run(int rows,int k,H* a,H* w,float* x,float* scale,void* out,float eps,int half_result,cudaStream_t stream){
  using Swizzle=cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>;
  using Tile=cutlass::gemm::GemmShape<M,256,32>;
  using Op=cutlass::epilogue::thread::LinearCombination<float,4,float,float>;
  using G=cutlass::gemm::device::Gemm<H,R,H,C,float,R,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
       Tile,cutlass::gemm::GemmShape<WM,WN,32>,cutlass::gemm::GemmShape<16,8,16>,Op,Swizzle,Stages,8,8,false>;
  using K=typename G::GemmKernel;
  cutlass::gemm::GemmCoord dims(rows,256,k);
  Swizzle sw;auto tiles=sw.get_tiled_shape(dims,{M,256,32},1);auto grid=sw.get_grid_shape(tiles);
  typename K::Params params{dims,tiles,{a,k},{w,k},{x,256},{x,256},{1.f,1.f},nullptr,nullptr,nullptr,nullptr};
  constexpr int shared=sizeof(typename K::SharedStorage);
  auto fn=gemm_with_norm<K,M>;
  if(shared>=49152){auto code=cudaFuncSetAttribute(fn,cudaFuncAttributeMaxDynamicSharedMemorySize,shared);if(code!=cudaSuccess)return code;}
  fn<<<grid,K::kThreadCount,shared,stream>>>(params,(float4*)x,(float4*)scale,out,rows,eps,bool(half_result));
  return cudaGetLastError();
}
extern "C" __declspec(dllexport) int spire_gemm_rms(int tile,int rows,int k,H*a,H*w,float*x,float*scale,void*out,float eps,int half_output,cudaStream_t st){
  switch(tile){case 0:return run<64,32,64,3>(rows,k,a,w,x,scale,out,eps,half_output,st);
  case 1:return run<128,64,64,3>(rows,k,a,w,x,scale,out,eps,half_output,st);
  case 2:return run<32,32,64,3>(rows,k,a,w,x,scale,out,eps,half_output,st);
  default:return run<64,32,64,4>(rows,k,a,w,x,scale,out,eps,half_output,st);}
}
