"""Check generated text: at every step, is the engine's token the one gemma.py finds likeliest?

  python check_text.py MODEL.gguf COUNT "QUESTION"
"""
import subprocess
import sys
from pathlib import Path

import numpy as np

NEAR = 0.02           # scores this close are a tie: the 16-bit cache rounds enough to swap them

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gemma import Gemma, rms_norm  # noqa: E402

path, count, question = sys.argv[1], sys.argv[2], sys.argv[3]
run = lambda *a: subprocess.run(a, capture_output=True, text=True, check=True).stdout
chat = f"<|turn>user\n{question}<turn|>\n<|turn>model\n"
prompt = [int(t) for t in run("llama-tokenize", "-m", path, "--ids", "--log-disable", "-p", chat).strip().strip("[]").split(",")]
made = [int(t) for t in run(HERE / "gemma", path, "ids", count, *map(str, prompt)).split()]
assert made, "the engine wrote nothing"

# One pass over everything gives gemma.py's scores at each step, because a token only sees earlier ones.
model = Gemma(path)
x = model.forward(prompt + made[:-1], layers=model.n_layers)[len(prompt) - 1:]
scores = model.logits(rms_norm(x, model.w("output_norm")))
best = scores.argmax(axis=-1)
top2 = np.sort(scores, axis=-1)[:, -2:]
differ = np.flatnonzero(best != made)
short = scores.max(axis=-1)[differ] - scores[differ, np.array(made)[differ]]      # how far from the best score
wrong = differ[short > NEAR]
print(repr("".join(map(model.text, made)))[:300])
print(f"{'OK  ' if not len(wrong) else 'FAIL'} {len(prompt)} prompt tokens, {len(made)} written, {len(wrong)} wrong,"
      f" {len(differ) - len(wrong)} swapped at a near-tie {np.round(short[short <= NEAR], 4).tolist()};"
      f" closest call: {np.min(top2[:, 1] - top2[:, 0]):.1e} between first and second")
sys.exit(bool(len(wrong)))
