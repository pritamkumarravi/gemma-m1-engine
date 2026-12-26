"""Turn GGUF tensor bytes into float32 NumPy arrays.

A Q4_0 block is 18 bytes and holds 32 weights that sit next to each other in a row:
  bytes 0-1   scale d (float16)
  bytes 2-17  low half of byte j is weight j, high half is weight j + 16
  weight = (code - 8) * d
"""
import numpy as np

BLOCK = np.dtype([("d", "<f2"), ("codes", "u1", 16)])   # 18 bytes, no padding


def unpack_q4_0(raw):
    """Q4_0 bytes -> flat float32 array, 32 values per block."""
    blocks = np.frombuffer(raw, BLOCK)
    codes = np.empty((len(blocks), 32), np.uint8)
    codes[:, :16] = blocks["codes"] & 0x0F
    codes[:, 16:] = blocks["codes"] >> 4
    out = codes.astype(np.float32)
    out -= 8
    out *= blocks["d"].astype(np.float32)[:, None]
    return out.reshape(-1)


def load(g, name, start=0, stop=None):
    """Load a tensor from a GGUF as float32, or only rows start:stop of it.

    Unpacked weights take 7.1x the space of Q4_0. The per-layer table would need
    9.4 GB, more than this Mac has, so read only the rows you need from it.
    """
    t = g.tensors[name]
    rows = t.shape[0]
    start, stop, _ = slice(start, stop).indices(rows)
    row_bytes = t.nbytes // rows
    raw = g.data(name)[start * row_bytes:stop * row_bytes]
    if t.type == "Q4_0":
        flat = unpack_q4_0(raw)
    elif t.type == "F32":
        flat = np.frombuffer(raw, "<f4")
    else:
        raise NotImplementedError(f"{name} is {t.type}")
    return flat.reshape(stop - start, *t.shape[1:])
