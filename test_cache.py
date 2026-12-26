"""Check that the KV cache changes nothing. "Without" means one pass over all tokens, no reuse.

  python test_cache.py MODEL.gguf text     write 12 tokens with the cache, then check each without
  python test_cache.py MODEL.gguf long     600 tokens in uneven pieces, across the 512-token window
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from gemma import Cache, Gemma, rms_norm

LIMIT = 1e-4          # largest allowed error for any one token, as a share of its RMS
path, test = sys.argv[1:]
model = Gemma(path)
ok = True


def tokenize(text):
    out = subprocess.run(["llama-tokenize", "-m", path, "--ids", "--log-disable", "-p", text],
                         capture_output=True, text=True, check=True).stdout
    return [int(t) for t in out.strip().strip("[]").split(",")]


if test == "text":
    prompt = tokenize("<|turn>user\nWhy is the sky blue?<turn|>\n<|turn>model\n")
    written = list(model.generate(prompt, 12))
    # A token only sees earlier ones, so a single pass gives what a cacheless run would pick at every step.
    without = model.forward(prompt + written[:-1])[len(prompt) - 1:].argmax(axis=-1).tolist()
    ok = written == without and len(written) == 12
    print("with cache:   ", repr("".join(map(model.text, written))))
    print("without cache:", repr("".join(map(model.text, without))))
else:
    ids = tokenize((Path(__file__).parent / "TENSOR_MAP.md").read_text())[:600]
    assert len(ids) == 600
    whole = model.forward(ids, layers=model.n_layers)
    cache, start = Cache(), 0
    for size in (300, 210, 1, 1, 1, 1, 84, 1, 1):      # single steps around token 512 and at the end
        began = time.time()
        part = model.forward(ids[start:start + size], layers=model.n_layers, cache=cache)
        want = whole[start:start + size]
        error = np.sqrt(((part - want) ** 2).mean(-1) / (want**2).mean(-1)).max()
        ok &= bool(error < LIMIT)
        print(f"  {'ok  ' if error < LIMIT else 'FAIL'} tokens {start:3}-{start + size - 1:3}"
              f"  worst error {error:.1e}  {time.time() - began:.1f} s")
        start += size
    held = {i: len(p) for i, (p, _, _) in cache.layers.items()}
    print(f"  stored tokens per layer: {held}, {cache.size() / 1e6:.1f} MB")
    ok &= sorted(held) == list(range(15)) and start == 600
print("PASS" if ok else "FAIL")
sys.exit(not ok)
