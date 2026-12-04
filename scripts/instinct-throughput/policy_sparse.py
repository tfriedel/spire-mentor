"""Read the nonzero 16-value blocks directly in the GPU observation encoder."""
import ctypes as ct
from functools import partial
from pathlib import Path

import cupy as cp
import policy_pool_bounds as bounds

_DENSE_READ = "if(col<nf) v=half_at(packet+m[2]+2*(orig*nf+col));"
_SPARSE_READ = r"""
if (col < nf) {
    const unsigned char* table = packet + m[2];
    const unsigned char* entry = table + orig * 6;
    unsigned mask = u16(entry + 4);
    unsigned bit = 1u << (col / 16);
    if (mask & bit) {
        unsigned offset = (unsigned)u16(entry) | ((unsigned)u16(entry + 2) << 16);
        unsigned block = __popc(mask & (bit - 1));
        v = half_at(table + offset + 32 * block + 2 * (col % 16));
    }
}
"""
source = bounds._gather.code
if source.count(_DENSE_READ) != 1:
    raise RuntimeError("unexpected dense numeric layout in the GPU encoder")
_gather = cp.RawKernel(source.replace(_DENSE_READ, _SPARSE_READ), "gather")


def packet_options_for(layout, dense_decoder):
    decoder = ct.CDLL(str(Path(__file__).with_name("sparse_parse.dll")))
    decoder.scan.argtypes = dense_decoder.scan.argtypes
    decoder.parse.argtypes = dense_decoder.parse.argtypes
    return {
        "packet_layout": partial(layout, decoder=decoder),
        "packet_embedding": partial(bounds.half_embedding, gather=_gather),
    }
