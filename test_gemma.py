"""Compare gemma.py with llama.cpp's saved intermediate results.

  python test_gemma.py MODEL.gguf REFDIR LAYERS TOKEN_ID...     LAYERS is a count, or `all`
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from gemma import Gemma

LIMIT = float(os.environ.get("LIMIT", 1e-4))          # largest allowed error, as a share of the reference's RMS

model, ref, layers = Gemma(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
ids = [int(a) for a in sys.argv[4:]]
layers = None if layers == "all" else int(layers)
failed = checked = 0


def note(name, ours):
    global failed, checked
    path = ref / f"{name}.bin"
    if not path.exists():
        return
    raw = path.read_bytes()
    dims = np.frombuffer(raw, "<i8", 4)
    theirs = np.frombuffer(raw, "<f4", offset=32)
    if theirs.size != ours.size:
        print(f"  FAIL {name}: ours {ours.shape}, reference {tuple(dims[::-1])}")
        failed += 1
        return
    error = np.sqrt(np.mean((ours.reshape(-1) - theirs) ** 2)) / np.sqrt(np.mean(theirs**2))
    checked += 1
    bad = not error < LIMIT
    failed += bad
    if bad or layers is not None or name.startswith(("l_out", "inp", "result")):
        print(f"  {'FAIL' if bad else 'ok  '} {name:22} {str(ours.shape):16} error {error:.1e}")


began = time.time()
model.forward(ids, note, layers)
print(f"{checked} results compared, {failed} failed, {time.time() - began:.1f} s")
sys.exit(bool(failed) or not checked)
