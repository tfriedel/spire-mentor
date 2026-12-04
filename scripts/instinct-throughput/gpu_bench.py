"""End-to-end CUDA benchmark of the published Instinct tensor file with its Rust game runner."""

import json
import os
from pathlib import Path
import struct

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
os.environ["CUPY_TF32"] = "0"
cuda_bin = str(Path(os.environ["CUDA_PATH"]) / "bin")
dll_directory = os.add_dll_directory(cuda_bin)
os.environ["PATH"] = cuda_bin + os.pathsep + os.environ["PATH"]
import numpy as np
import cupy as cp

ROOT = Path(__file__).resolve().parent
WEIGHTS = Path(os.environ["SPIRE_INSTINCT_WEIGHTS"])
with WEIGHTS.open("rb") as f:
    assert f.read(4) == b"E2EW"
    version, size = struct.unpack("<II", f.read(8))
    assert version == 1
    header = json.loads(f.read(size))
    payload = f.read()
assert len(payload) == header["data_bytes"]
layout = header["layout"]
dims = header["net"]
D, H = dims["dim"], dims["n_heads"]
C, F, P = layout["n_cat"], layout["n_cont"], layout["n_prior"]
weights = {
    e["name"]: cp.asarray(
        np.ndarray(e["shape"], "<f4", buffer=payload, offset=e["offset"])
    )
    for e in header["tensors"]
}
del payload
small_config = list(
    zip(layout["small_cols"], layout["small_absent"], layout["small_offsets"])
)
columns = cp.asarray(
    layout["id_cols"] + [v for entry in small_config for v in entry], dtype=np.int32
)
blocks = []
for i in range(dims["n_layers"]):
    w = {
        k.removeprefix(f"blocks.{i}."): v
        for k, v in weights.items()
        if k.startswith(f"blocks.{i}.")
    }
    w["gate"] = cp.concatenate([w["w1.weight"], w["v.weight"]])
    blocks.append(w)
for head in ("head_combat", "head_ooc"):
    weights[head + ".kind_cache"] = (
        weights["kind.weight"] @ weights[head + ".kind.weight"].T
    )

silu = cp.ElementwiseKernel(
    "float32 x", "float32 y", "y = x / (1.0f + expf(-x))", "spire_silu"
)
swiglu = cp.ElementwiseKernel(
    "float32 x, float32 v",
    "float32 y",
    "y = (x / (1.0f + expf(-x))) * v",
    "spire_swiglu",
)


def norm(x, w):
    return (
        x
        * cp.reciprocal(
            cp.sqrt(
                (x * x).mean(axis=-1, keepdims=True) + np.float32(layout["rmsnorm_eps"])
            )
        )
        * w
    )
