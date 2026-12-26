"""Check the tokenizer: the same token numbers as llama.cpp for real text, hard cases and random text.

  python check_tokenizer.py MODEL.gguf
"""
import random
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUF  # noqa: E402

path = sys.argv[1]
vocabulary = GGUF(path).meta["tokenizer.ggml.tokens"]
random.seed(1)
hard = ["", " ", "  ", "   leading", "trailing   ", "\ttabs\t\tand spaces  ", "don't I'LL", "3.14159 1,000,000 0x1F", "a" * 300, " " * 100, "=" * 77,
        "नमस्ते दुनिया, आप कैसे हैं?", "日本語のテキスト。", "مرحبا بالعالم", "Привет, мир", "naïve café e\u0301", "👩‍👩‍👧‍👦 🇮🇳 👍🏽", "\u200b\ufeff\u00a0x", "\U0001F9FF\U000E0041\U00013000",
        "▁already▁", "<0x41> <|turn>user <turn|> <bos> <|think|> <unk> <|not_a_token|> <<|turn>>", "x\r", "\x01\x7f", "∫x·e²ˣ dx = ½"]
pool = [chr(c) for r in ((32, 127), (0xA1, 0x250), (0x391, 0x450), (0x905, 0x940), (0x4E00, 0x4F00), (0x1F600, 0x1F640)) for c in range(*r)]
lines = [("".join(random.choices(pool, k=random.randint(1, 60)))) for _ in range(3000)]
# pieces of real tokens glued together, which gives merges many ways to go wrong
lines += ["".join(random.choices(vocabulary[300:], k=random.randint(2, 12))).replace("\n", "").replace("\r", "") for _ in range(6000)]
newlines = "".join("x" + "\n" * n for n in range(1, 60))
code = "\n".join((HERE / f).read_text() for f in ("gemma.cpp", "kernels.metal", "check_text.py", "../TENSOR_MAP.md", "../README.md"))
failed = 0
for name, text in (("hard cases", "\n".join(hard)), ("random text", "\n".join(lines)), ("newlines", newlines), ("code and prose", code)):
    for mode, flags in (("special", []), ("plain", ["--no-parse-special"])):
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="") as f:
            f.write(text)
            f.flush()
            out = subprocess.run(["llama-tokenize", "-m", path, "--ids", "--log-disable", "--no-bos", "--no-escape", "-f", f.name, *flags], capture_output=True, text=True, check=True).stdout
        want = [int(t) for t in out.strip().strip("[]").split(",")]
        got = [int(t) for t in subprocess.run([HERE / "gemma", path, "encode", mode], input=text.encode(), capture_output=True, check=True).stdout.split()]
        at = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), None if len(got) == len(want) else min(len(got), len(want)))
        failed += at is not None
        print(f"{'OK  ' if at is None else 'FAIL'} {name}, {mode}: {len(want)} tokens"
              + ("" if at is None else f"; first difference at {at}: ours {[vocabulary[t] for t in got[at - 2:at + 4]]}, llama.cpp {[vocabulary[t] for t in want[at - 2:at + 4]]}"))
sys.exit(bool(failed))
