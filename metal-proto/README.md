# Q4_0 kernel prototype, M1 (7 GPU cores), 26 Dec 2026

Question: can a pass that checks 2-8 tokens cost about the same as a 1-token pass?
Answer: yes for 2-3 rows. For 4-8 rows, only partly.

One pass multiplies the 277 Q4_0 matrices a token reads (1.282 GB, per-layer table excluded) by
R vectors. It leaves out attention scores, norms and sampling, so it is not a full decode pass.

## Result
Median of 170 interleaved passes, 47 s of continuous load. Every kernel matches NumPy to
2e-6 of the output RMS.

| Rows | llama.cpp default | Best found | Kernel |
|---|---|---|---|
| 1 | 22.0 ms | 22.0 ms | llama.cpp's |
| 2 | 34.1 ms | **23.2 ms** | `rows:2:4:4` |
| 3 | 34.1 ms | **25.6 ms** | `rows:3:4:4` |
| 5 | 34.2 ms | **31.3 ms** | llama.cpp's tiles, reshaped: `llama:5:2:4` |
| 8 | 34.8 ms (short run) | **31.4 ms** | `llama:8:2:4` |

Reading the weights and doing nothing else takes 22.3 ms.

## Why
- llama.cpp uses 8x8 tiles for 2-8 rows, so 2 rows cost the arithmetic of 8: 36.5 GFLOP, or 16 ms
  at the M1's 2.29 TFLOPS peak, before unpacking. It chose this on an M3 Ultra.
- `rows` unpacks each weight once and multiplies it by only the rows that exist.
- `rows` collapses at 4 rows (44.5 ms). Mostly registers: keeping the vectors as 16-bit floats,
  with nothing else changed, gave 30.1 ms. That loses precision (error 3e-3), so it is not used.
- Tiles win from 4 rows up. On this M1 they prefer 2 tiles x 4 SIMD groups to the default.

## Tried at 4 rows, all slower than the reshaped tiles
| Kernel | ms |
|---|---|
| `rows`, 4 / 2 / 1 matrix rows at a time | 44.5 / 40.9 / 72.3 |
| `rows8`, 8 lanes per block | 37.1 |
| `split`, half a block at a time | 36.6 |

## In a real engine
`few-row-q4_0.patch` adds the kernel and the smaller tiles to llama.cpp build 13368. The built copy is
in `../llama.cpp-patched`. `GGML_METAL_FEW_ROWS=3` turns both on; unset gives the stock kernels.

Full decode pass, llama-batched-bench, two runs each:

| Rows | 1 | 2 | 3 | 4 | 5 | 8 |
|---|---|---|---|---|---|---|
| Off, ms | 27-28 | 40.3 | 41 | 42.3 | 43.4 | 47 |
| On, ms | 27-28 | 29.7 | 34 | 39.4 | 40.3 | 43 |

Real tok/s is in the main README.

## Not done
- Tiles were swept at 5 rows only. Vision, other models and other quants were not tested.

## Use
```
swiftc -O bench.swift -o bench
python check.py MODEL.gguf rows:2:4:4        # writes ops.json, compares with NumPy
./bench ops.json 10 llama:2 rows:2:4:4       # times full passes
```
`third_party/llama.cpp` holds unmodified llama.cpp files (MIT), used only as the baseline.
