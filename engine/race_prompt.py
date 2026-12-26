"""Race the engine against llama-bench at reading prompts, in alternating runs.

  python race_prompt.py MODEL.gguf TOKENS [PAIRS]

Ours includes reading the last token through all 35 layers and picking the next one, so it is the full wait
for the first token. llama-bench times its own prompt test, after a warm-up. Ours warms up once too.
"""
import json
import random
import re
import statistics as st
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
model, n, pairs = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 6
text = "\n".join((HERE / f).read_text() for f in ("../TENSOR_MAP.md", "../README.md", "gemma.cpp", "kernels.metal"))
ids = subprocess.run([HERE / "gemma", model, "encode", "plain"], input=text, capture_output=True, text=True, check=True).stdout.split()[:n]
assert len(ids) == n, "not enough text"


def ours():
    err = subprocess.run([HERE / "gemma", model, "ids", "1", *ids], capture_output=True, text=True, check=True).stderr
    return n * 1000 / float(re.search(r"tokens in (\d+) ms", err).group(1))


def theirs():
    out = subprocess.run(["llama-bench", "-m", model, "-p", str(n), "-n", "0", "-r", "1", "-ngl", "999", "-fa", "1", "-o", "json"],
                         capture_output=True, text=True, check=True).stdout
    return json.loads(out)[0]["avg_ts"]


ours()
ratios, a, b = [], [], []
for i in range(pairs):
    got = {f: f() for f in ([ours, theirs] if i % 2 else [theirs, ours])}
    a.append(got[ours]), b.append(got[theirs]), ratios.append(got[ours] / got[theirs])
random.seed(1)
boot = sorted(st.median(random.choices(ratios, k=pairs)) for _ in range(10000))
print(f"{n} tokens: ours {st.median(a):.0f}, llama-bench {st.median(b):.0f} tok/s, {st.median(ratios):.2f}x "
      f"(95% range {boot[250]:.2f} to {boot[9750]:.2f}), won {sum(r > 1 for r in ratios)} of {pairs}; medians", flush=True)
