"""Race the engine against llama.cpp's server, both drafting, in alternating runs.

  python race.py MODEL.gguf LLAMA_SERVER chat|maths OUR_DRAFTS THEIR_DRAFTS [TOKENS]

Speed is the writing speed after the first token, at temperature 0. Both get the same token ids.
Compare only within one race: the Mac slows down as it heats up.
"""
import json
import os
import random
import re
import statistics as st
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROMPTS = {
    "chat": ["Explain why the sky is blue to a curious teenager.",
             "Give me a simple weekly plan for learning GPU programming.",
             "Compare renting and owning a GPU for a student."],
    "maths": ["How many positive integers less than 1000 are divisible by 3 or 5, but not both?",
              "A bag has 5 red and 3 blue balls. I draw 2 without replacement. What is the probability that both are the same colour?",
              "Evaluate the integral of x*e^(2x) from 0 to 1. Give the exact answer."],
}
model, server, kind, ours, theirs = sys.argv[1:6]
tokens = int(sys.argv[6]) if len(sys.argv) > 6 else 256
PORT, HERE = 9941, Path(__file__).resolve().parent


def post(path, **body):
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(request, timeout=120))


def run_ours(ids):
    out = subprocess.run([HERE / "gemma", model, "ids", str(tokens), *map(str, ids)], env={**os.environ, "DRAFTS": ours},
                         capture_output=True, text=True, check=True)
    speed, accepted, drafted = re.search(r"then ([\d.]+) tok/s; (\d+) of (\d+)", out.stderr).groups()
    return float(speed), int(accepted) / int(drafted), [int(t) for t in out.stdout.split()]


def run_theirs(ids):
    r = post("/completion", prompt=ids, n_predict=tokens, temperature=0, return_tokens=True, cache_prompt=False)
    t = r["timings"]
    return t["predicted_per_second"], t.get("draft_n_accepted", 0) / max(1, t.get("draft_n", 0)), r["tokens"]


drafter = str(Path(model).parent / "mtp-gemma-4-E2B-it.gguf")
log = open(os.devnull, "w")
process = subprocess.Popen([server, "-m", model, "-md", drafter, "--spec-type", "draft-mtp", "--spec-draft-n-max", theirs, "-ngl", "999",
                            "-fa", "on", "-c", "8192", "-np", "1", "--no-mmproj", "--port", str(PORT),
                            "--reasoning", "on" if kind == "maths" else "off"], stdout=log, stderr=log)
try:
    for _ in range(60):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{PORT}/health", timeout=2)
            break
        except OSError:
            assert process.poll() is None, "the server stopped"
            time.sleep(1)
    prompts = []
    for p in PROMPTS[kind]:
        text = post("/apply-template", messages=[{"role": "user", "content": p}])["prompt"]
        prompts.append(post("/tokenize", content=text, add_special=True, parse_special=True)["tokens"])
    run_ours(prompts[0]), run_theirs(prompts[0])               # warm-up
    ratios = []
    for turn in range(2):
        for i, ids in enumerate(prompts):
            pair = [run_ours, run_theirs] if (turn + i) % 2 else [run_theirs, run_ours]
            got = {f: f(ids) for f in pair}
            (a, a_ok, a_ids), (b, b_ok, b_ids) = got[run_ours], got[run_theirs]
            same = next((n for n, (x, y) in enumerate(zip(a_ids, b_ids)) if x != y), min(len(a_ids), len(b_ids)))
            ratios.append((a / b, a, b))
            print(f"prompt {i + 1}: ours {a:5.1f} ({a_ok:.0%} accepted)   theirs {b:5.1f} ({b_ok:.0%})   {a / b:.2f}x   "
                  f"{len(a_ids)} and {len(b_ids)} tokens, same for the first {same}", flush=True)
finally:
    process.terminate()
    process.wait()
random.seed(1)
r = [x for x, _, _ in ratios]
boot = sorted(st.mean(random.choices(r, k=len(r))) for _ in range(10000))
print(f"{kind}: ours {st.mean(a for _, a, _ in ratios):.1f}, theirs {st.mean(b for _, _, b in ratios):.1f} tok/s, "
      f"{st.mean(r):.2f}x ({boot[250]:.2f} to {boot[9750]:.2f}), won {sum(x > 1 for x in r)} of {len(r)}")
