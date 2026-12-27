# Gemma 4 E2B on an M1, from scratch

An inference engine for one model on one laptop: Gemma 4 E2B (4-bit) on a MacBook Air M1 with 8 GB.
C++ and Metal, no ML libraries. I built it to learn how inference works. On this machine it also
writes faster than llama.cpp.

## Speed
Tokens per second after the first token, temperature 0, alternating runs. Both use the same model file and drafter.

| | This engine | llama.cpp | |
|---|---|---|---|
| Chat, drafting | **57.0** | 41.3 | 1.38x |
| Maths with thinking, drafting | **106.0** | 64.3 | 1.65x |
| No drafting | **39.8** | 36.5 | 1.09x |

MacBook Air M1, 7 GPU cores, macOS 27.2.1, llama.cpp build 13368, 26 Dec 2026. Drafting: 3 prompts, twice, 256 tokens each;
2 drafts for chat and 6 for maths, against llama.cpp's 3 and 6. With 4 drafts for llama.cpp, maths was 1.73x.
The Mac slows down as it heats up, and the lead changes with it: two earlier chat races gave 1.50x and 1.59x.
No drafting: 8 pairs against `llama-bench`.
A copy of llama.cpp that I patched with a faster 2-3 row kernel is closer: 1.26x behind in chat (1.37x earlier) and 1.48x in maths.
Other Macs, models and settings were not tested.

Reading a prompt, in tokens per second (medians of alternating runs against `llama-bench`, 27 Dec 2026, with a browser open):

| Prompt length | This engine | llama.cpp | | Pairs won |
|---|---|---|---|---|
| 128 | 637 | **789** | 0.81x | 0 of 12 |
| 512 | **880** | 865 | 1.05x | 11 of 12 |
| 1024 | **947** | 859 | 1.12x | 12 of 12 |
| 4096 | **788** | 689 | 1.13x | 6 of 6 |

This engine's time also includes picking the first new token. The browser slowed both down: a day earlier, before the last change to
attention, the four lengths gave 707, 1089, 1106 and 956 against 804, 1103, 1060 and 788 (0.89x, 0.98x, 1.05x, 1.21x).

Long chats: with about 7,500 tokens in the chat, sharing one read of the cache between the attention heads made writing 1.17x faster
with 2 guesses and 1.32x with 6, compared with this engine before that change. Short chats stayed the same. The table at the top is from before it.

## Why it is faster
Writing a token means reading 1.283 GB of weights. This Mac's GPU reads 58.4 GB/s, so that takes at least 22 ms:
**45.5 tokens per second is the ceiling** without drafting, whatever the code does. The arithmetic is small in comparison.

Drafting gets past that. A small model guesses the next few tokens, and the big one checks them all with a single read
of the weights. That only pays if checking 3 tokens costs little more than 1:

- **A multiply for 2-3 tokens** unpacks each weight once and uses it for every token. llama.cpp does the arithmetic of 8.
- **A multiply for 4-8 tokens** works on 32 matrix rows at a time, so each token value it loads is used more often. That cut
  a pass over the matrices from 38 to 32 ms, whether for 4 tokens or 8, which makes 6 guesses worth it for maths.
- **As many guesses as pay off.** The chats make 6 guesses a round while more than 65% of recent ones are right, as in maths and code,
  and 2 otherwise. The text is the same either way. The races above used fixed numbers.
- **Drafting without the CPU.** The GPU picks each guess and looks up its embedding itself, so a round is two passes.
- **Work prepared ahead.** The CPU writes the next pass's commands while the GPU runs the current one.
- **Attention that shares its reads.** All 8 heads use one read of the cache, split into 7 parts, one per GPU core. With 2 guesses,
  a round now takes about as long at 7,500 tokens as at 100; with 6 it still grows, from 46 to 55 ms.
- **A 16-bit cache and merged small kernels** save about 0.7 ms per token.

A round with 2 guesses takes about 31 ms, against 25 ms for a single token.

## Is it correct?
Every stage is checked against a slower one that is easier to trust: llama.cpp, then NumPy, then Metal.

- `gemma.py`, the whole model in plain NumPy, matches llama.cpp to about 1e-5 in all 35 layers.
- The GPU version matches `gemma.py` to about 1e-5 with a 32-bit cache, and about 1e-3 with the 16-bit one it normally uses.
- All 860 drafted tokens in `check_text.py` runs were the ones `gemma.py` finds likeliest.

- The tokenizer gives the same tokens as llama.cpp on about 194,000 tokens of code, prose, emoji and random text.
- With the same random seed, the text is the same with and without drafting. The chat format matches Gemma's own template.

## Use
You need an Apple Silicon Mac, Xcode's command line tools, and these two files from
[unsloth/gemma-4-E2B-it-qat-GGUF](https://huggingface.co/unsloth/gemma-4-E2B-it-qat-GGUF), in one folder:
`gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf` and `mtp-gemma-4-E2B-it.gguf`.

```
cd engine && make
./gemma /path/to/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf chat          # or: chat maths, which turns on thinking
```

It is a chat in the terminal that remembers up to 8192 tokens. For the same in your browser, with llama.cpp's chat page:

```
./get_page.sh                                                      # once: copies the page out of your installed llama.cpp
./gemma /path/to/gemma-4-E2B-it-qat-UD-Q4_K_XL.gguf chat web       # opens http://localhost:9932
```

Only this Mac can reach it. Other programs can use it too: it answers `/v1/chat/completions` in the usual OpenAI format, one
answer at a time, with `temperature`, `top_k`, `top_p`, `seed` and `max_tokens`. Other sampling settings are ignored, and there are
no tools, images or audio. Tested with the page of build 13368.

It picks tokens at random with the model's recommended settings (top-k 64, top-p 0.95, temperature 1), which makes
chat a little slower than in the table: about 60 tokens per second in one test. The checks also need llama.cpp
(`brew install llama.cpp`) and Python with NumPy and Jinja2.

Both chats keep the model in memory for 3 minutes after an answer, about 1.4 GB, so that the next one starts at once. Otherwise
macOS takes that memory back within seconds and the first word takes 1 to 1.5 seconds. `HOLD=n` sets another number of seconds.

## Where to start reading
| File | What it is |
|---|---|
| `TENSOR_MAP.md` | What each tensor in the file does |
| `gemma.py`, `drafter.py` | The model and the drafter in NumPy |
| `engine/kernels.metal` | The GPU code |
| `engine/gemma.cpp` | The forward pass, cache and drafting |
| `engine/tokenizer.cpp`, `engine/sampler.h`, `engine/chat.cpp` | Text to tokens, picking a token, the conversation |
| `engine/server.mm` | The web server |
| `engine/race.py` | The benchmark against llama.cpp |
| `metal-proto/` | The experiment behind the 2-3 token multiply |

## Credits
Written with Claude Code. The model is Google's [Gemma 4](https://arxiv.org/abs/2607.02770), quantised by Unsloth.
[llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) is the reference and the opponent. `mul_tiles` and `mul_many` in `engine/kernels.metal` use
its method for 4-32 tokens, and `metal-proto/third_party/` holds a few of its files, with their licence.

## Licence
MIT, see `LICENSE`. The llama.cpp files keep their own MIT licence and copyright.
