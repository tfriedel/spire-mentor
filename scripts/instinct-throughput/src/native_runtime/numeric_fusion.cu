#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm_universal_with_broadcast.h"
#include "cutlass/epilogue/thread/linear_combination_residual_block.h"
#include "cutlass/epilogue/thread/linear_combination_bias_elementwise.h"
#include "cutlass/epilogue/thread/activation.h"
using H=cutlass::half_t;
using R=cutlass::layout::RowMajor;
using C=cutlass::layout::ColumnMajor;
struct SimpleSilu {CUTLASS_HOST_DEVICE float operator()(float v)const{return v/(1.f+expf(-v));}};
using InOp=cutlass::epilogue::thread::LinearCombinationBiasElementwise<H,float,float,H,H,8,SimpleSilu,cutlass::plus<float>,false,float>;
using OutOp=cutlass::epilogue::thread::LinearCombinationResidualBlock<float,float,float,float,4,
    cutlass::epilogue::thread::Identity,cutlass::plus,cutlass::epilogue::thread::Identity>;
template<typename Out,typename Op,int M,int N,int WM,int WN>
int run(int m,int n,int k,const void* a,const void*w,const void*c,void*d,void*bias,float beta,cudaStream_t stream){
 using G=cutlass::gemm::device::GemmUniversalWithBroadcast<H,R,H,C,Out,R,float,cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
     cutlass::gemm::GemmShape<M,N,32>,cutlass::gemm::GemmShape<WM,WN,32>,cutlass::gemm::GemmShape<16,8,16>,Op,
     cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,3,8,8>;
 typename G::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,{m,n,k},1,{1.f,beta},a,w,c,d,bias,nullptr,
       0,0,0,0,0,0,k,k,n,n,0,n);
 G op;auto err=op.can_implement(args);if(err!=cutlass::Status::kSuccess)return int(err);
 err=op.initialize(args,nullptr,stream);if(err!=cutlass::Status::kSuccess)return int(err);return int(op.run(stream));
}
extern "C" __declspec(dllexport) int num_layer(int side,int tile,int rows,int k,const void*x,const void*w,void*bias,void*out,cudaStream_t st){
 if(!side){
  if(tile==0)return run<H,InOp,128,128,64,64>(rows,512,k,x,w,nullptr,out,bias,0.f,st);
  return run<H,InOp,128,64,64,32>(rows,512,k,x,w,nullptr,out,bias,0.f,st);
 }
 if(tile==0)return run<float,OutOp,128,128,64,64>(rows,256,k,x,w,out,out,bias,1.f,st);
 return run<float,OutOp,128,64,64,32>(rows,256,k,x,w,out,out,bias,1.f,st);
}
