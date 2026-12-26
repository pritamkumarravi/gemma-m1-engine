"""Check the drafter: compare all 262144 scores behind each of 4 guesses with drafter.py's, after
a short prompt and after one longer than the sliding window.

  python check_draft.py MODEL.gguf          (the drafter must be in the same folder)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from drafter import Drafter  # noqa: E402
from gemma import Cache, Gemma, rms_norm  # noqa: E402

path, engine, COUNT = sys.argv[1], os.environ.get("ENGINE", str(HERE / "gemma")), 4
main = Gemma(path)
drafter = Drafter(str(Path(path).parent / "mtp-gemma-4-E2B-it.gguf"), main)
text = "<|turn>user\n" + (HERE.parent / "TENSOR_MAP.md").read_text()
ids = subprocess.run(["llama-tokenize", "-m", path, "--ids", "--log-disable", "-p", text], capture_output=True, text=True, check=True).stdout
ids = [int(t) for t in ids.strip().strip("[]").split(",")]
failed = 0
for length in (20, 700):
    cache, prompt, last = Cache(), ids[:length], ids[length]
    final = rms_norm(main.forward(prompt, layers=main.n_layers, cache=cache)[-1:], main.w("output_norm"))
    want = list(drafter.draft(last, final, cache, COUNT))
    for kv, limit in (("32", 1e-4), ("16", 5e-3)):
        env = {**os.environ, "DRAFTS": str(COUNT), "LAST": str(last), "DUMP_ONLY": "mtp_scores", **({"KV32": "1"} if kv == "32" else {})}
        with tempfile.TemporaryDirectory() as out:
            made = subprocess.run([engine, path, "dump", out, "35", "8", *map(str, prompt)], env=env, capture_output=True, text=True, check=True).stdout.split()
            got = [np.frombuffer((Path(out) / f"mtp_scores-{j}.bin").read_bytes(), "<f4", offset=32) for j in range(COUNT)]
        errors = [float(np.sqrt(np.mean((a - b) ** 2) / np.mean(b**2))) for a, b in zip(got, want)]
        good = max(errors) < limit and [int(t) for t in made] == [int(s.argmax()) for s in want]
        failed += not good
        print(f"{'OK  ' if good else 'FAIL'} {length} tokens, {kv}-bit cache: worst error {max(errors):.1e}, guesses {' '.join(made)}")
sys.exit(bool(failed))
