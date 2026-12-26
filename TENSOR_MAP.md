# Gemma 4 E2B: where each tensor goes

Shapes are NumPy order, (outputs, inputs), so `y = W @ x`. GGUF stores them reversed.
Roles come from the `gguf` name table and mlx-lm's `gemma4_text.py`.
Shapes are checked by `python tensor_map.py <model.gguf>`.

`H` is the head size: 256 in sliding layers, 512 in global layers (4, 9, 14, 19, 24, 29, 34).
`F` is the MLP width: 6144 in layers 0-14, 12288 in layers 15-34.
`norm(w, x)` is RMSNorm: `x / sqrt(mean(x^2) + 1e-6) * w`.

## 1. Before the layers (once per token)

| Step | Tensor | Shape |
|---|---|---|
| `x = token_embd[id] * sqrt(1536)` | `token_embd` | (262144, 1536) |
| `a = per_layer_token_embd[id] * sqrt(256)`, split into 35 x 256 | `per_layer_token_embd` | (262144, 8960) |
| `b = per_layer_model_proj @ x / sqrt(1536)`, split into 35 x 256 | `per_layer_model_proj` | (8960, 1536) |
| `b = norm(per_layer_proj_norm, b)`, on each 256 slice | `per_layer_proj_norm` | (256,) |
| `ple = (a + b) / sqrt(2)`; layer i uses `ple[i]` | none | |

## 2. Each layer i (`blk.i.*`)

**Attention**

| Step | Tensor | Shape |
|---|---|---|
| `h = norm(attn_norm, x)` | `attn_norm` | (1536,) |
| `q = attn_q @ h`, split into 8 heads | `attn_q` | (8H, 1536) |
| `q = rope(norm(attn_q_norm, q))` | `attn_q_norm` | (H,) |
| `k = attn_k @ h` (layers 0-14 only) | `attn_k` | (H, 1536) |
| `k = rope(norm(attn_k_norm, k))` (layers 0-14 only) | `attn_k_norm` | (H,) |
| `v = attn_v @ h` (layers 0-14 only) | `attn_v` | (H, 1536) |
| `v = norm(1, v)`: normalised, but with no weight in the file | none | |
| `h = softmax(q @ k.T + mask) @ v`: no `1/sqrt(H)` scaling | none | |
| `h = attn_output @ h` | `attn_output` | (1536, 8H) |
| `x = x + norm(post_attention_norm, h)` | `post_attention_norm` | (1536,) |

Layers 15-34 take `k` and `v` from layer 13 (sliding) or layer 14 (global).

**MLP**

| Step | Tensor | Shape |
|---|---|---|
| `h = norm(ffn_norm, x)` | `ffn_norm` | (1536,) |
| `h = gelu(ffn_gate @ h) * (ffn_up @ h)` | `ffn_gate`, `ffn_up` | (F, 1536) each |
| `h = ffn_down @ h` | `ffn_down` | (1536, F) |
| `x = x + norm(post_ffw_norm, h)` | `post_ffw_norm` | (1536,) |

**Per-layer input**

| Step | Tensor | Shape |
|---|---|---|
| `h = gelu(inp_gate @ x) * ple[i]` | `inp_gate` | (256, 1536) |
| `h = proj @ h` | `proj` | (1536, 256) |
| `x = x + norm(post_norm, h)` | `post_norm` | (1536,) |
| `x = x * layer_output_scale` | `layer_output_scale` | (1,) |

`gelu` is the tanh approximation.

## 3. After the layers

| Step | Tensor | Shape |
|---|---|---|
| `x = norm(output_norm, x)` | `output_norm` | (1536,) |
| `logits = token_embd @ x`: the embedding table is reused | `token_embd` | (262144, 1536) |
| `logits = 30 * tanh(logits / 30)` | none | |

## RoPE

Dimension j is paired with j + H/2 (not with its neighbour j + 1). Pair j rotates by
`position / base^(2j/H)`.

- Sliding layers: base 10000, H = 256, all 128 pairs rotate.
- Global layers: base 1000000, H = 512, only the first 64 of 256 pairs rotate.
  `rope_freqs` (256,) holds one divisor per pair: 64 values of 1, then 192 of 1e30,
  which makes the angle effectively zero.
