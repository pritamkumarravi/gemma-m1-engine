"""Check prompt reading: the scores after a prompt must be those of gemma.py, for lengths around the sizes
at which the engine switches method. Uses the 32-bit cache, so that the limit can be strict.

  python check_prompt.py MODEL.gguf
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gemma import Gemma, rms_norm  # noqa: E402

LIMIT = 3e-4          # NumPy itself is off by 1.5e-4 after 2 tokens, compared with 64-bit weights
path, failed = sys.argv[1], 0
engine = os.environ.get("ENGINE", str(HERE / "gemma"))
text = "<bos>" + (HERE.parent / "TENSOR_MAP.md").read_text()
ids = subprocess.run([engine, path, "encode", "special"], input=text, capture_output=True, text=True, check=True).stdout.split()
lengths = (2, 3, 4, 8, 9, 32, 33, 127, 128, 129, 256, 257, 600, 900)
model = Gemma(path)
x = model.forward([int(i) for i in ids[:max(lengths)]], layers=model.n_layers)[[n - 1 for n in lengths]]
want = model.logits(rms_norm(x, model.w("output_norm")))
for n, scores in zip(lengths, want):
    with tempfile.TemporaryDirectory() as folder:
        file = Path(folder) / "scores"
        subprocess.run([engine, path, "ids", "1", *ids[:n]], check=True, capture_output=True, env={**os.environ, "KV32": "1", "SCORES": str(file)})
        got = np.fromfile(file, "<f4")
    got = model.softcap * np.tanh(got / model.softcap)
    error = float(np.sqrt(np.mean((got - scores) ** 2) / np.mean(scores**2)))
    failed += not error < LIMIT
    print(f"{'OK  ' if error < LIMIT else 'FAIL'} {n} tokens: error {error:.1e}")
sys.exit(bool(failed))
