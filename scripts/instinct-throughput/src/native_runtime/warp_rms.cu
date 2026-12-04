#include <cuda_fp16.h>
__device__ __forceinline__ float sum4(float4 x){
 float a=__fadd_rn(__fmul_rn(x.x,x.x),__fmul_rn(x.y,x.y));
 float b=__fadd_rn(__fmul_rn(x.z,x.z),__fmul_rn(x.w,x.w));
 return __fadd_rn(a,b);
}
__device__ __forceinline__ float4 add4(float4 a,float4 b){
 return make_float4(__fadd_rn(a.x,b.x),__fadd_rn(a.y,b.y),__fadd_rn(a.z,b.z),__fadd_rn(a.w,b.w));
}
__device__ __forceinline__ float4 scale4(float4 a,float4 s,float inv){
 return make_float4(__fmul_rn(__fmul_rn(a.x,inv),s.x),__fmul_rn(__fmul_rn(a.y,inv),s.y),
                    __fmul_rn(__fmul_rn(a.z,inv),s.z),__fmul_rn(__fmul_rn(a.w,inv),s.w));
}
__device__ __forceinline__ void half4(void* dst,int i,float4 x){
 half2* h=(half2*)dst+2*i;h[0]=__floats2half2_rn(x.x,x.y);h[1]=__floats2half2_rn(x.z,x.w);
}
extern "C" __global__ void warp_rms(float4* x,const float4* delta,const float4* bias,
 const float4* scale,void* out,int rows,float eps,int add,int hasbias,int half_result){
 int tid=blockIdx.x*blockDim.x+threadIdx.x,row=tid/32,l=threadIdx.x&31;
 if(row>=rows)return;
 int i=row*64+l;float4 a=x[i],b=x[i+32];
 if(add){
   float4 aa=delta[i],bb=delta[i+32];
   if(hasbias){aa=add4(aa,bias[l]);bb=add4(bb,bias[l+32]);}
   a=add4(a,aa);b=add4(b,bb);x[i]=a;x[i+32]=b;
 }
 float lo=sum4(a),hi=sum4(b);
 #pragma unroll
 for(int step=1;step<8;step*=2){
   lo=__fadd_rn(lo,__shfl_down_sync(0xffffffffu,lo,step,8));
   hi=__fadd_rn(hi,__shfl_down_sync(0xffffffffu,hi,step,8));
 }
 float total=__shfl_sync(0xffffffffu,lo,0);
 #pragma unroll
 for(int q=1;q<4;q++) total=__fadd_rn(total,__shfl_sync(0xffffffffu,lo,q*8));
 #pragma unroll
 for(int q=0;q<4;q++) total=__fadd_rn(total,__shfl_sync(0xffffffffu,hi,q*8));
 float inv=0.f;
 if(l==0)inv=__fdiv_rn(1.f,__fsqrt_rn(__fadd_rn(total*0.00390625f,eps)));
 inv=__shfl_sync(0xffffffffu,inv,0);
 float4 y=scale4(a,scale[l],inv),z=scale4(b,scale[l+32],inv);
 if(half_result){half4(out,i,y);half4(out,i+32,z);}
 else {((float4*)out)[i]=y;((float4*)out)[i+32]=z;}
}
