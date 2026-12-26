"""Check q4_0.py: one block by hand, then every weight against the gguf package.

Usage: python test_q4_0.py model.gguf
"""
import struct
import sys
import time

import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

from gguf_reader import GGUF
from q4_0 import load, unpack_q4_0

# By hand: d = 0.5, low halves count 0..15, high halves count 15..0.
raw = struct.pack("<e", 0.5) + bytes(j | (15 - j) << 4 for j in range(16))
want = [(j - 8) * 0.5 for j in range(16)] + [(7 - j) * 0.5 for j in range(16)]
assert unpack_q4_0(raw).tolist() == want
print("OK: hand-made block")

g = GGUF(sys.argv[1])
reference = {t.name: t for t in GGUFReader(sys.argv[1]).tensors}
assert reference.keys() == g.tensors.keys()

weights = 0
seconds = 0.0
code_counts = np.zeros(16, np.int64)
for name, t in g.tensors.items():
    rows = t.shape[0]
    step = max(1, 2**24 * rows // t.params)      # about 16 M weights at a time
    for a in range(0, rows, step):
        b = min(a + step, rows)
        began = time.perf_counter()
        ours = load(g, name, a, b)
        seconds += time.perf_counter() - began
        theirs = dequantize(reference[name].data[a:b], reference[name].tensor_type)
        assert ours.shape == (b - a, *t.shape[1:]), name
        assert np.isfinite(ours).all(), name
        assert np.array_equal(ours, theirs), f"{name} rows {a}:{b} differ"
        weights += ours.size
        if t.type == "Q4_0" and name != "per_layer_token_embd.weight":
            packed = np.frombuffer(g.data(name)[a * t.nbytes // rows:b * t.nbytes // rows],
                                   np.uint8).reshape(-1, 18)[:, 2:]
            by_byte = np.bincount(packed.ravel(), minlength=256).reshape(16, 16)
            code_counts += by_byte.sum(0) + by_byte.sum(1)   # low halves + high halves
assert weights == sum(t.params for t in g.tensors.values())
print(f"OK: {len(g.tensors)} tensors, {weights:,} weights identical to the gguf package")
print(f"Our unpacking: {seconds:.1f} s, {weights / seconds / 1e6:.0f} M weights/s")
print("Share of each value of (code - 8), per-layer table excluded:")
for code, n in enumerate(code_counts):
    print(f"  {code - 8:+d}  {n / code_counts.sum():6.2%}")
