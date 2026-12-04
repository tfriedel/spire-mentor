"""Native packet indexing for the packed benchmark; preserves each game's observations."""

import ctypes as ct
import numpy as np
import peak_packed as runner

dll = ct.CDLL(str(runner.ROOT / "sparse_parse.dll"))
ptr = ct.c_void_p
sz = ct.c_size_t
dll.scan.argtypes = [ct.c_void_p, sz, sz, ptr]
dll.parse.argtypes = [ct.c_void_p, sz, sz] + [ptr] * 9
dll.choose.argtypes = [ptr, ptr, sz, ptr]
assert (runner.C, runner.F, runner.layout["tf_hidden"]) == (32, 210, 4)


def choose(scores, splits):
    choices = np.empty(len(splits) - 1, np.uint32)
    if dll.choose(
        scores.ctypes.data, splits.ctypes.data, len(choices), choices.ctypes.data
    ):
        raise ValueError("non-finite policy score")
    return choices
