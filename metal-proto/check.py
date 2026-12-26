"""Compare kernel outputs with NumPy, using the unpacker verified in stage 1.

  python check.py MODEL.gguf               write ops.json for the bench
  python check.py MODEL.gguf VARIANT...    run each variant on the check tensors and compare
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUF  # noqa: E402
from q4_0 import load  # noqa: E402

CHECK = {"blk.0.attn_k.weight", "blk.4.attn_q.weight", "blk.0.ffn_down.weight", "blk.15.ffn_gate.weight",
         "blk.15.ffn_down.weight", "blk.0.proj.weight", "per_layer_model_proj.weight"}
g = GGUF(sys.argv[1])
ops = [{"name": t.name, "offset": t.offset, "rows": t.shape[0], "cols": t.shape[1], "bytes": t.nbytes, "check": t.name in CHECK}
       for t in g.tensors.values() if t.type == "Q4_0" and t.name != "per_layer_token_embd.weight"]
(HERE / "ops.json").write_text(json.dumps({"path": str(Path(sys.argv[1]).resolve()), "ops": ops}))
print(f"{len(ops)} matrices, {sum(o['bytes'] for o in ops) / 1e9:.3f} GB")

variants = sys.argv[2:]
if variants:
    with tempfile.TemporaryDirectory() as d:
        subprocess.run([HERE / "bench", HERE / "ops.json", "check", d, *variants], check=True)
        x = np.fromfile(f"{d}/x.bin", "<f4")
        W = {o["name"]: load(g, o["name"]) for o in ops if o["check"]}
        for v in variants:
            R, worst = int(v.split(":")[1]), 0.0
            for name, w in W.items():
                want = x[:R * w.shape[1]].reshape(R, -1).astype(np.float64) @ w.T.astype(np.float64)
                got = np.fromfile(f"{d}/{v}|{name}.bin", "<f4").reshape(R, -1)
                worst = max(worst, np.abs(got - want).max() / np.sqrt((want ** 2).mean()))
            print(f"{'OK  ' if worst < 1e-4 else 'FAIL'} {v:18} worst error {worst:.1e} of the output RMS")
