"""Check the C++ code against Python: the file reader, then kernel outputs against NumPy.

  python check.py MODEL.gguf VARIANT...
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUF  # noqa: E402
from q4_0 import load  # noqa: E402

model, variants = sys.argv[1], sys.argv[2:]
g, ok = GGUF(model), True

lines = subprocess.run([HERE / "bench", model, "list"], check=True, capture_output=True, text=True).stdout.splitlines()
types = {"0": "F32", "1": "F16", "2": "Q4_0"}
theirs = {n: (types[t], int(o), int(b), tuple(map(int, reversed(s)))) for n, t, o, b, *s in map(str.split, lines)}
ours = {t.name: (t.type, t.offset, t.nbytes, tuple(t.shape)) for t in g.tensors.values()}
ok &= theirs == ours
print(f"{'OK  ' if theirs == ours else 'FAIL'} reader: {len(theirs)} tensors, same type, offset, size and shape as Python's")

if variants:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([HERE / "bench", model, "check", d, *variants], check=True)
        x = np.fromfile(f"{d}/x.bin", "<f4")
        names = sorted({p.name.split("|")[1][:-4] for p in Path(d).glob("*|*.bin")})
        weights = {n: load(g, n) for n in names}
        for v in variants:
            R, worst = int(v.split(":")[1]), 0.0
            for name, w in weights.items():
                want = x[:R * w.shape[1]].reshape(R, -1).astype(np.float64) @ w.T.astype(np.float64)
                got = np.fromfile(f"{d}/{v}|{name}.bin", "<f4").reshape(R, -1)
                worst = max(worst, np.abs(got - want).max() / np.sqrt((want**2).mean()))
            good = len(names) == 7 and worst < 1e-4
            ok &= good
            print(f"{'OK  ' if good else 'FAIL'} {v:18} worst error {worst:.1e} of the output RMS")
sys.exit(not ok)
