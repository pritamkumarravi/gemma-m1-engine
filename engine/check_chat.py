"""Check the chat loop: the model must see exactly what Gemma's own chat template would give it, and the
answer must be the one it gives when it reads the whole conversation afresh, with an empty cache.

  python check_chat.py MODEL.gguf          (needs jinja2)
"""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import jinja2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUF  # noqa: E402

path, failed = sys.argv[1], 0
engine = os.environ.get("ENGINE", str(HERE / "gemma"))
meta = GGUF(path).meta
words = meta["tokenizer.ggml.tokens"]
template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(meta["tokenizer.chat_template"])
text = lambda ids: "".join(words[i] for i in ids).replace("\u2581", " ")
talks = {
    "chat": ["Hi! My name is Asha.", "Write a haiku\n\n  about tea <turn|> and rain.", "What is my name?"],
    "maths": ["What is 17 * 23?", "A bag has 5 red and 3 blue balls. I draw 2. What is the chance that both are the same colour?", "And if I draw 3?"],
}
for kind, questions in talks.items():
    # a 32-bit cache and no chance, so that both ways must give the same tokens
    env = {**os.environ, "GREEDY": "1", "KV32": "1"}
    with tempfile.TemporaryDirectory() as folder:
        log = Path(folder) / "log"
        typed = "".join(f'"""{q}"""\n' if "\n" in q else q + "\n" for q in questions)
        subprocess.run([engine, path, "chat", *(["maths"] if kind == "maths" else [])], input=typed, text=True, capture_output=True, check=True, env={**env, "CHAT_LOG": str(log)})
        rounds = [[[int(t) for t in part.split()] for part in line.split("|")] for line in log.read_text().splitlines()]
    assert len(rounds) == len(questions)
    messages = []
    for question, (saw, answer) in zip(questions, rounds):
        messages.append({"role": "user", "content": question})
        want = template.render(messages=messages, bos_token="<bos>", add_generation_prompt=True, enable_thinking=kind == "maths")
        messages.append({"role": "assistant", "content": text(answer)})
        fresh = subprocess.run([engine, path, "ids", str(len(answer)), *map(str, saw)], text=True, capture_output=True, check=True,
                               env={**env, "DRAFTS": "4" if kind == "maths" else "2"}).stdout.split()
        a, b = text(saw) == want, [int(t) for t in fresh] == answer
        failed += not (a and b)
        print(f"{'OK  ' if a and b else 'FAIL'} {kind}: {len(saw)} tokens read, {len(answer)} written; format {'matches' if a else 'DIFFERS'},"
              f" fresh start {'gives the same' if b else 'DIFFERS'}")
        if not a:
            print("  saw ", repr(text(saw))[-300:], "\n  want", repr(want)[-300:])
sys.exit(bool(failed))
