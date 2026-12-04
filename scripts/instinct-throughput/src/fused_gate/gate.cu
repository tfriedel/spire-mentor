#include <cuda_runtime.h>
#include <cmath>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "device/dual_gemm.h"

using H = cutlass::half_t;
using Row = cutlass::layout::RowMajor;
using Col = cutlass::layout::ColumnMajor;
using Scale = cutlass::epilogue::thread::LinearCombination<H,8,float,float,
    cutlass::epilogue::thread::ScaleType::Nothing>;

struct Gate {
    struct Params {};
    CUTLASS_HOST_DEVICE Gate(Params const&) {}
    CUTLASS_HOST_DEVICE bool is_source_needed() const {return false;}
    CUTLASS_HOST_DEVICE void set_k_partition(int,int) {}
    CUTLASS_DEVICE cutlass::Array<H,8> operator()(const cutlass::Array<float,8>& u,
                                                 const cutlass::Array<float,8>& v) const {
        cutlass::Array<H,8> out;
        CUTLASS_PRAGMA_UNROLL
        for(int j=0;j<8;++j)out[j]=H((u[j]/(1.0f+expf(-u[j])))*v[j]);
        return out;
    }
};

template<int M,int N,int WM,int WN>
int run(int rows,const H* x,const H* w,H* out,cudaStream_t stream){
    using G=cutlass::gemm::device::DualGemm<H,Row,H,Col,Col,H,Row,float,
        cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,cutlass::gemm::GemmShape<M,N,32>,
        cutlass::gemm::GemmShape<WM,WN,32>,cutlass::gemm::GemmShape<16,8,16>,
        Scale,Scale,Gate,cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1>,3,false,false,false>;
    typename G::Arguments args(cutlass::gemm::DualGemmMode::kGemm,{rows,704,256},
        {x,256},{w,256},{nullptr,704},{nullptr,704},{w+704*256,256},{nullptr,704},{nullptr,704},{out,704});
    G op;
    auto status=op.can_implement(args);
    if(status!=cutlass::Status::kSuccess)return int(status);
    status=op.initialize(args,nullptr,stream);
    if(status!=cutlass::Status::kSuccess)return int(status);
    return int(op(stream));
}
extern "C" __declspec(dllexport) int gate(int variant,int rows,const H* x,const H* w,H* out,cudaStream_t stream){
    if(variant==0)return run<128,64,64,32>(rows,x,w,out,stream);
    if(variant==1)return run<64,64,32,32>(rows,x,w,out,stream);
    return run<64,128,32,64>(rows,x,w,out,stream);
}
