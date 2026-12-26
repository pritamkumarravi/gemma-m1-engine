# Gemma 4 E2B on an M1, from scratch

An inference engine for one model on one laptop: Gemma 4 E2B (4-bit) on a MacBook Air M1 with 8 GB.
C++ and Metal, no ML libraries. I built it to learn how inference works. On this machine it also
writes faster than llama.cpp.

## Speed
Tokens per second after the first token, temperature 0, alternating runs. Both use the same model file and drafter.

| | This engine | llama.cpp | |
|---|---|---|---|
| Chat, drafting | **61.9** | 41.4 | 1.50x |
| Maths with thinking, drafting | **84.7** | 62.3 | 1.36x |
| No drafting | **39.8** | 36.5 | 1.09x |

MacBook Air M1, 7 GPU cores, macOS 27.2.1, llama.cpp build 13368, 26 Dec 2026. Drafting: 3 prompts, twice, 256 tokens each;
2 drafts for chat and 4 for maths, against llama.cpp's 3 and 4. No drafting: 8 pairs against `llama-bench`.
A copy of llama.cpp that I patched with a faster 2-3 row kernel reached 47.9 and 66.8, still 1.37x and 1.34x behind.
Other Macs, models and settings were not tested.

**llama.cpp is still faster at reading prompts:** 1121 against about 713 tokens per second.

## Why it is faster
Writing a token means reading 1.283 GB of weights. This Mac's GPU reads 58.4 GB/s, so that takes at least 22 ms:
**45.5 tokens per second is the ceiling** without drafting, whatever the code does. The arithmetic is small in comparison.

Drafting gets past that. A small model guesses the next few tokens, and the big one checks them all with a single read
of the weights. That only pays if checking 3 tokens costs little more than 1:

- **A multiply for 2-3 tokens** unpacks each weight once and uses it for every token. llama.cpp does the arithmetic of 8.
- **Drafting without the CPU.** The GPU picks each guess and looks up its embedding itself, so a round is two passes.
- **Work prepared ahead.** The CPU writes the next pass's commands while the GPU runs the current one.
- **A 16-bit cache and merged small kernels** save about 0.7 ms per token.

A round with 2 guesses takes about 31 ms, against 25 ms for a single token.

## Is it correct?
Every stage is checked against a slower one that is easier to trust: llama.cpp, then NumPy, then Metal.

- `gemma.py`, the whole model in plain NumPy, matches llama.cpp to about 1e-5 in all 35 layers.
- The GPU version matches `gemma.py` to about 1e-5 with a 32-bit cache, and about 1e-3 with the 16-bit one it normally uses.
- All 860 drafted tokens in `check_text.py` runs were the ones `gemma.py` finds likeliest.

## Use
You need an Apple Silicon Mac, Xcode's command line tools, `llama-tokenize` (`brew install llama.cpp`), and these two files from
[unsloth/gemma-4-E2B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF), in one folder:
`gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` and `mtp-gemma-4-E2B-it.gguf`.

```
cd engine && make
MODEL=/path/to/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf
IDS=$(llama-tokenize -m $MODEL --ids --log-disable -p $'<|turn>user\nWhy is the sky blue?<turn|>\n<|turn>model\n' | tr -d '[],')
DRAFTS=2 ./gemma $MODEL say 200 $(echo $IDS)
```

It always picks the likeliest token. There is no tokenizer, sampling or chat window yet.

## Where to start reading
| File | What it is |
|---|---|
| `TENSOR_MAP.md` | What each tensor in the file does |
| `gemma.py`, `drafter.py` | The model and the drafter in NumPy |
| `engine/kernels.metal` | The GPU code |
| `engine/gemma.cpp` | The forward pass, cache and drafting |
| `engine/race.py` | The benchmark against llama.cpp |
| `metal-proto/` | The experiment behind the 2-3 token multiply |

## Credits
Written with Claude Code. The model is Google's [Gemma 4](https://arxiv.org/abs/2607.02770), quantised by Unsloth.
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) is the reference and the opponent. `mul_tiles` in `engine/kernels.metal` uses
its method for 4-8 tokens, and `metal-proto/third_party/` holds a few of its files, with their licence.

## Licence
MIT, see `LICENSE`. The llama.cpp files keep their own MIT licence and copyright.
