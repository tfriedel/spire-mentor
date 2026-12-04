"""Index visible Rust observations for the GPU encoder."""
import numpy as np
import peak_native as native
import peak_packed as policy
from peak_packed import cp


def layout(buf, count, *, decoder=None):
    if decoder is None:
        decoder = native.dll
    address = np.frombuffer(buf, np.uint8).ctypes.data
    sizes = np.empty(2, np.int32)
    if decoder.scan(address, len(buf), count, sizes.ctypes.data):
        raise ValueError("invalid game packet")
    tokens, actions = map(int, sizes)
    m = np.empty((count, 9), np.int32)
    positions = np.empty((tokens, 2), np.int32)
    options = np.empty(actions, np.int32)
    kinds = np.empty(actions, np.uint8)
    splits = np.empty(count + 1, np.int32)
    games = np.empty(actions, np.int32)
    combat = np.empty(count, np.uint8)
    refpos = np.empty(count, np.int32)
    refnum = np.empty(count, np.int32)
    fields = (m, positions, options, kinds, splits, games, combat, refpos, refnum)
    visible = decoder.parse(
        address, len(buf), count, *[a.ctypes.data for a in fields]
    )
    if not 0 < visible <= tokens:
        raise ValueError("invalid visible tokens")
    return m, positions[:visible], options, kinds, splits, games, []


policy.parts = layout
