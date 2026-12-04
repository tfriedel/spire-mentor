"""Packed CUDA inference with real game seeds and optional mixed-precision linear layers."""

import os
import struct

os.environ.setdefault("CUPY_GPU_MEMORY_LIMIT", "3600000000")
import gpu_bench as base
from gpu_bench import (
    cp,
    np,
    D,
    H,
    C,
    F,
    P,
    dims,
    layout,
    ROOT,
    WEIGHTS,
    weights,
    blocks,
)
from cupy.cuda import cublas

packet_embeddings = cp.RawKernel(
    r"""
#include <cuda_fp16.h>
__device__ int u16(const unsigned char* p) {return p[0]+256*p[1];}
__device__ float half_at(const unsigned char* p) {return __half2float(__ushort_as_half(u16(p)));}
extern "C" __global__ void gather(
 const unsigned char *packet, const int *meta, const int2 *map, const int*spec,
 const float *ids,const float *gain,const float *sect,const float *small,
 const float *prior,const float *pg,float*x,float*stem,
 int d,int nc,int nf,int np,int ns,int maincol) {
 int t=blockIdx.y, col=blockIdx.x*blockDim.x+threadIdx.x;
 int2 loc=map[t];const int*m=meta+9*loc.x;int orig=loc.y;
 const unsigned char *c=packet+m[1]+2*nc*orig;
 if(col<d) {
  float a=sect[(int)packet[m[0]+orig]*d+col],bag=0;
  for(int k=0;k<4;k++) a+=ids[u16(c+2*spec[k])*d+col]*gain[k*d+col];
  for(int k=0;k<ns;k++) {const int*s=spec+4+3*k;int cv=u16(c+2*s[0]);if(cv!=s[1])bag+=small[(cv+s[2])*d+col];}
  float total=0,denom=0;
  for(int j=0;j<m[6];j++) if(u16(packet+m[3]+j*2)==orig) {
   float w=half_at(packet+m[5]+j*2); total+=w*ids[u16(packet+m[4]+j*2)*d+col];denom+=w;}
  x[t*d+col]=(a+bag)+total/fmaxf(denom,1.f)*pg[col];
 }
 if(col<nf+np) {
  float v=0;
  if(col<nf) v=half_at(packet+m[2]+2*(orig*nf+col));
  else {int k=col-nf; v=prior[u16(c+2*maincol)*np+k];float total=0,denom=0;
   for(int j=0;j<m[6];j++) if(u16(packet+m[3]+j*2)==orig){
    float w=half_at(packet+m[5]+j*2); total+=w*prior[u16(packet+m[4]+j*2)*np+k];denom+=w;}
   v+=total/fmaxf(denom,1.f);}
  stem[t*(nf+np)+col]=copysignf(log1pf(fabsf(v)),v);
 }
}""",
    "gather",
)
# One warp per 64-dimensional attention head. Each row sees only its own game's keys.
ragged_attn = cp.RawKernel(
    r"""
extern "C" __global__ void attend(const float*qkv,const int2*map,const int*meta,
 const int*query,int gather,float*out) {
 int oi=blockIdx.x, qi=gather?query[oi]:oi, head=threadIdx.y, lane=threadIdx.x;
 int t0=meta[9*map[qi].x+7], t1=meta[9*map[qi].x+8];
 const float*q=qkv+qi*768+head*64+lane;
 float q0=q[0], q1=q[32], v0=0,v1=0, denom=0, mx=-1.e30f;
 for(int t=t0;t<t1;t++) {
  const float*k=qkv+t*768+256+head*64+lane;
  float p=q0*k[0]+q1*k[32];
  for(int i=16;i>0;i/=2) p+=__shfl_down_sync(0xffffffff,p,i);
  p=__shfl_sync(0xffffffff,p,0)*0.125f;
  float m=fmaxf(mx,p), a=__expf(mx-m), b=__expf(p-m);
  v0=v0*a+b*k[256];v1=v1*a+b*k[288];denom=denom*a+b;mx=m;
 }
 out[oi*256+head*64+lane]=v0/denom;
 out[oi*256+head*64+lane+32]=v1/denom;
}""",
    "attend",
)
assert (D, H) == (256, 4)
alpha = np.array(1.0, dtype=np.float32)
beta = np.array(0.0, dtype=np.float32)
fp16 = {}


def mm(x, w, mixed):
    if not mixed:
        return x @ w.T
    key = (w.data.ptr, w.shape)
    if key not in fp16:
        fp16[key] = cp.ascontiguousarray(w, dtype=cp.float16)
    a = fp16[key]
    b = cp.ascontiguousarray(x, dtype=cp.float16)
    nout, k = w.shape
    rows = b.shape[0]
    out = cp.empty((rows, nout), cp.float32)
    cublas.gemmEx(
        cp.cuda.device.get_cublas_handle(),
        1,
        0,
        nout,
        rows,
        k,
        alpha.ctypes.data,
        a.data.ptr,
        2,
        k,
        b.data.ptr,
        2,
        k,
        beta.ctypes.data,
        out.data.ptr,
        0,
        nout,
        cublas.CUBLAS_COMPUTE_32F,
        cublas.CUBLAS_GEMM_DEFAULT_TENSOR_OP,
    )
    return out


def parts(buf, count):
    at = tot = 0
    meta = []
    maps = []
    actions = []
    kinds = []
    split = [0]
    which = []
    refs = []
    for j in range(count):
        nt, na, p, combat, nr = struct.unpack_from("<5I", buf, at)
        sec = at + 20
        flags = sec + nt
        cat = flags + nt
        cont = cat + nt * C * 2
        act = cont + nt * F * 2
        kind = act + 2 * na
        pt = kind + na
        pv = pt + 2 * p
        pw = pv + 2 * p
        ref = pw + 2 * p
        at = ref + 4 * nr
        visible = (np.frombuffer(buf, "u1", nt, flags) & layout["tf_hidden"]) == 0
        idx = np.flatnonzero(visible).astype(np.int32)
        remap = np.cumsum(visible, dtype=np.int32) - 1 + tot
        chosen = np.frombuffer(buf, "<u2", na, act)
        assert visible[0] and np.all(visible[chosen])
        maps.append(np.column_stack((np.full(len(idx), j, np.int32), idx)))
        meta.append([sec, cat, cont, pt, pv, pw, p, tot, tot + len(idx)])
        actions.append(remap[chosen])
        kinds.append(np.frombuffer(buf, "u1", na, kind))
        split.append(split[-1] + na)
        which.extend([j] * na)
        refs.append(np.frombuffer(buf, "<f4", nr, ref))
        tot += len(idx)
    assert at == len(buf)
    return (
        np.asarray(meta, np.int32),
        np.concatenate(maps),
        np.concatenate(actions),
        np.concatenate(kinds),
        split,
        np.asarray(which, np.int32),
        refs,
    )


def _encode_tokens(x, stem, meta, m, tm, acts, fast, mixed, fused_gate):
    w = weights
    count = len(meta)
    start = meta[:, 7]
    if fast:
        hidden = fast.bias_silu_half(
            mm(stem, w["num.inp.weight"], mixed), w["num.inp.bias"]
        )
        fast.residual_bias(
            x, mm(hidden, w["num.out.weight"], mixed), w["num.out.bias"], x
        )
    else:
        x += (
            mm(
                base.silu(mm(stem, w["num.inp.weight"], mixed) + w["num.inp.bias"]),
                w["num.out.weight"],
                mixed,
            )
            + w["num.out.bias"]
        )
    qidx = cp.asarray(np.concatenate((start, acts)))
    add_norm = globals().get("residual_norm") if mixed else None
    normalized = base.norm(x, blocks[0]["n1.weight"]) if add_norm else None
    for i, blk in enumerate(blocks):
        qkv = mm(
            normalized if add_norm else base.norm(x, blk["n1.weight"]),
            blk["qkv.weight"],
            mixed,
        )
        last = i == len(blocks) - 1
        if last:
            x = x[qidx]
        o = cp.empty_like(x)
        ragged_attn((len(x),), (32, 4), (qkv, tm, m, qidx, np.int32(last), o))
        delta = mm(o, blk["out.weight"], mixed)
        if add_norm:
            norm2 = add_norm(x, delta, blk["n2.weight"])
        else:
            x += delta
            norm2 = base.norm(x, blk["n2.weight"])
        gated = fused_gate(norm2, blk["gate"]) if mixed and fast and fused_gate else None
        if gated is None:
            ff = mm(norm2, blk["gate"], mixed)
            u, v = cp.split(ff, 2, axis=-1)
            gated = fast.swiglu_half(u, v) if fast else base.swiglu(u, v)
        delta = mm(gated, blk["w2.weight"], mixed)
        if add_norm:
            normalized = add_norm(
                x, delta, w["norm.weight"] if last else blocks[i + 1]["n1.weight"]
            )
        else:
            x += delta
    x = normalized if add_norm else base.norm(x, w["norm.weight"])
    return x


def infer(buf, count, mixed, device_result=False, device_packet=None, *, packet_layout=None,
          packet_embedding=None, fused_gate=None, backbone=None):
    decode = parts if packet_layout is None else packet_layout
    meta, maps, acts, kinds, split, which, refs = decode(buf, count)
    start = meta[:, 7]
    nc = len(maps)
    w = weights
    m = cp.asarray(meta)
    tm = cp.asarray(maps)
    fast = globals().get("extra_math") if mixed else None
    x = cp.empty((nc, D), cp.float32)
    stem_width = getattr(packet_embedding, "stem_width", F + P)
    stem = cp.empty((nc, stem_width), cp.float16 if fast else cp.float32)
    gather = fast.half_embedding if fast else packet_embeddings
    if packet_embedding is not None:
        if not fast:
            raise ValueError("sparse packets require the mixed-precision embedding")
        gather = packet_embedding
    gather(
        ((max(D, F + P) + 127) // 128, nc),
        (128,),
        (
            cp.asarray(np.frombuffer(buf, "u1"))
            if device_packet is None
            else device_packet,
            m,
            tm,
            base.columns,
            w["ids.weight"],
            w["id_gain"],
            w["sec.weight"],
            w["small.weight"],
            w["prior"],
            w["pool_gain"],
            x,
            stem,
            *map(np.int32, (D, C, F, P, len(base.small_config), layout["main_col"])),
        ),
    )
    encoder = _encode_tokens if backbone is None else backbone
    x = encoder(x, stem, meta, m, tm, acts, fast, mixed, fused_gate)
    state = x[:count]
    options = x[count:]
    # The combat bit is the fourth u32 in each frame header.
    combat = np.frombuffer(buf, np.uint8)[meta[:, 0] - 8]
    rows = cp.asarray(which)
    kk = cp.asarray(kinds)

    def read_head(name):
        fused_head = globals().get("packed_head") if mixed else None
        if fused_head:
            return fused_head(options, state, rows, kk, name, w, mm)
        z = mm(options, w[name + ".opt.weight"], False) + w[name + ".opt.bias"]
        z += (
            mm(state, w[name + ".state.weight"], False)[rows]
            + w[name + ".kind_cache"][kk]
        )
        return (
            mm(base.silu(z), w[name + ".out.weight"], False) + w[name + ".out.bias"]
        ).ravel()

    if combat.all():
        score = read_head("head_combat")
    elif not combat.any():
        score = read_head("head_ooc")
    else:
        score = cp.where(
            cp.asarray(combat)[rows], read_head("head_combat"), read_head("head_ooc")
        )
    if device_result:
        return score, split, refs
    scores = cp.asnumpy(score)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite logits")
    return scores, split, refs
