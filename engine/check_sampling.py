"""Check random picks: 40000 of them for one token, against the odds worked out from gemma.py's scores.

  python check_sampling.py MODEL.gguf
"""
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gemma import Gemma  # noqa: E402

path, N, failed = sys.argv[1], 40000, 0
run = lambda *a, text=None: subprocess.run([HERE / "gemma", path, *a], input=text, capture_output=True, text=True, check=True).stdout.split()
model = Gemma(path)
for text in ("<bos>My favourite animal is the", "<bos><|turn>user\nWrite a story.<turn|>\n<|turn>model\nThe"):
    ids = run("encode", "special", text=text)
    scores = model.forward([int(i) for i in ids], last_only=True)[-1].astype(float)
    top = np.argsort(-scores)[:64]
    p = np.exp(scores[top] - scores[top[0]])
    p /= p.sum()
    keep = np.searchsorted(np.cumsum(p), 0.95) + 1             # the fewest that hold 95%
    top, p = top[:keep], p[:keep] / p[:keep].sum()
    got = Counter(int(t) for t in run("pick", str(N), *ids))
    seen = np.array([got[int(t)] for t in top])
    chi2, spread = ((seen - N * p) ** 2 / (N * p)).sum(), len(p) - 1        # about `spread` if the odds are right
    good = not set(got) - set(top.tolist()) and chi2 < spread + 4 * (2 * spread) ** 0.5
    failed += not good
    print(f"{'OK  ' if good else 'FAIL'} {keep} possible tokens, likeliest {p[0]:.1%}: chi-squared {chi2:.0f}, expected about {spread}")
sys.exit(bool(failed))
