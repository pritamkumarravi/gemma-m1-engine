"""Gemma 4 E2B forward pass in plain NumPy. Written to be read and trusted, not to be fast.

Every step follows TENSOR_MAP.md. Arrays are (tokens, features).
Weights are unpacked when needed and dropped again: all of them at once would need 9 GB.

  python gemma.py MODEL.gguf COUNT TOKEN_ID...     continues the prompt by COUNT tokens
"""
import sys

import numpy as np

from gguf_reader import GGUF
from q4_0 import load


def rms_norm(x, weight=1.0, eps=1e-6):
    """Scale each vector to a root-mean-square of 1, then apply a learned gain per feature.

    Keeps values in a steady range from layer to layer. Only the length changes, not the direction.
    """
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * weight


def gelu(x):
    """Smooth gate: about 0 for negative x, about x for positive x (tanh approximation)."""
    return 0.5 * x * (1 + np.tanh(np.sqrt(2 / np.pi).astype(np.float32) * (x + 0.044715 * x**3)))


def softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))      # subtracting the max avoids overflow
    return e / e.sum(axis=-1, keepdims=True)


def rope(x, positions, base, divisor=1.0):
    """Write each token's position into its vector by rotating pairs of features.

    x is (tokens, heads, H). Feature j pairs with j + H/2 and turns by position / base^(2j/H):
    fast for small j, slow for large j, like the hands of a clock. The dot product of two rotated
    vectors depends only on how far apart the tokens are, which is what attention needs.
    """
    half = x.shape[-1] // 2
    freq = 1 / (base ** (np.arange(half) / half) * divisor)
    angle = (positions[:, None] * freq)[:, None, :]    # (tokens, 1, half), the same for every head
    cos, sin = np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)
    a, b = x[..., :half], x[..., half:]
    return np.concatenate([a * cos - b * sin, a * sin + b * cos], axis=-1)


class Cache:
    """Keys and values of the tokens seen so far, so that a new token costs one row of work.

    A token's key and value never change once computed, because it only looks backwards.
    Only layers 0-14 store anything. Sliding layers forget what has left their window.
    """

    def __init__(self):
        self.seen = 0          # tokens processed so far, which is also the next token's position
        self.layers = {}       # layer -> (positions, keys, values)

    def add(self, i, positions, k, v, window=None):
        new = positions, k, v
        if i in self.layers:
            # the first new token reaches back window - 1 tokens; nothing older is needed again
            first = positions[0] - window + 1 if window else 0
            keep = self.layers[i][0] >= first
            new = tuple(np.concatenate([old[keep], n]) for old, n in zip(self.layers[i], new))
        self.layers[i] = new

    def size(self):
        return sum(k.nbytes + v.nbytes for _, k, v in self.layers.values())


class Gemma:
    def __init__(self, path):
        self.g = GGUF(path)
        m = lambda key: self.g.meta["gemma4." + key]
        self.n_layers = m("block_count")
        self.d = m("embedding_length")
        self.ple = m("embedding_length_per_layer_input")
        self.heads = m("attention.head_count")
        self.sliding = m("attention.sliding_window_pattern")
        self.window = m("attention.sliding_window")
        self.n_own_kv = self.n_layers - m("attention.shared_kv_layers")
        self.head_size = {True: m("attention.key_length_swa"), False: m("attention.key_length")}
        self.rope_base = {True: m("rope.freq_base_swa"), False: m("rope.freq_base")}
        self.rope_divisor = {True: 1.0, False: self.w("rope_freqs")}
        self.softcap = m("final_logit_softcapping")

    def w(self, name):
        return load(self.g, name + ".weight")

    def rows(self, name, ids):
        """Look up a few rows of a table without unpacking the rest."""
        return np.concatenate([load(self.g, name + ".weight", i, i + 1) for i in ids])

    def embed(self, ids):
        """Token ids -> the starting vectors, and each layer's own 256 numbers per token."""
        x = self.rows("token_embd", ids) * np.float32(self.d**0.5)
        # half of the per-layer input depends only on the token, half on its embedding
        a = self.rows("per_layer_token_embd", ids) * np.float32(self.ple**0.5)
        b = x @ self.w("per_layer_model_proj").T * np.float32(self.d**-0.5)
        a, b = (v.reshape(len(ids), self.n_layers, self.ple) for v in (a, b))
        return x, (a + rms_norm(b, self.w("per_layer_proj_norm"))) * np.float32(0.5**0.5)

    def kv_layer(self, i):
        """Whose keys and values layer i reads: its own, or for 15-34 the last owner of its kind."""
        if i < self.n_own_kv:
            return i
        return max(j for j in range(self.n_own_kv) if self.sliding[j] == self.sliding[i])

    def attention(self, i, x, positions, cache, note):
        """Each token gathers information from itself and the tokens before it."""
        t, H, kind = len(x), self.head_size[self.sliding[i]], self.sliding[i]
        turn = lambda v: rope(v, positions, self.rope_base[kind], self.rope_divisor[kind])

        # query: what is this token looking for?
        q = (x @ self.w(f"blk.{i}.attn_q").T).reshape(t, self.heads, H)
        q = turn(rms_norm(q, self.w(f"blk.{i}.attn_q_norm")))
        note("Qcur_pos", q)

        # key: what does each token offer? value: what does it hand over if chosen?
        if i < self.n_own_kv:
            k = (x @ self.w(f"blk.{i}.attn_k").T).reshape(t, 1, H)
            v = (x @ self.w(f"blk.{i}.attn_v").T).reshape(t, 1, H)
            k, v = turn(rms_norm(k, self.w(f"blk.{i}.attn_k_norm"))), rms_norm(v)
            note("Kcur_pos", k)
            note("Vcur_normed", v)
            # one K/V head, shared by all 8 query heads
            cache.add(i, positions, k[:, 0], v[:, 0], self.window if kind else None)
        k_positions, k, v = cache.layers[self.kv_layer(i)]

        scores = q.transpose(1, 0, 2) @ k.T            # (heads, new tokens, stored tokens); no 1/sqrt(H) here
        age = positions[:, None] - k_positions[None, :]
        hidden = (age < 0) | (kind & (age >= self.window))
        scores = np.where(hidden, -np.inf, scores).astype(np.float32)
        mixed = (softmax(scores) @ v).transpose(1, 0, 2).reshape(t, self.heads * H)
        return mixed @ self.w(f"blk.{i}.attn_output").T

    def layer(self, i, x, ple, positions, cache, note=lambda name, value: None):
        norm = lambda name, v: rms_norm(v, self.w(f"blk.{i}.{name}"))

        # 1. attention: tokens exchange information
        h = norm("attn_norm", x)
        note("attn_norm", h)
        h = norm("post_attention_norm", self.attention(i, h, positions, cache, note))
        note("attn_post_norm", h)
        x = x + h
        note("attn_out", x)

        # 2. MLP: each token is processed on its own. `gate` decides how much of `up` passes.
        h = norm("ffn_norm", x)
        note("ffn_norm", h)
        h = gelu(h @ self.w(f"blk.{i}.ffn_gate").T) * (h @ self.w(f"blk.{i}.ffn_up").T)
        h = h @ self.w(f"blk.{i}.ffn_down").T
        note("ffn_out", h)
        x = x + norm("post_ffw_norm", h)
        note("pe_in", x)

        # 3. per-layer input: mix in this layer's own 256 numbers for the token
        h = gelu(x @ self.w(f"blk.{i}.inp_gate").T) * ple
        h = norm("post_norm", h @ self.w(f"blk.{i}.proj").T)
        note("per_layer_embd_out", h)
        x = (x + h) * self.w(f"blk.{i}.layer_output_scale")
        note("l_out", x)
        return x

    def logits(self, x, chunk=32768):
        """Score every vocabulary token by its dot product with the final vector."""
        rows = self.g.tensors["token_embd.weight"].shape[0]
        out = [x @ load(self.g, "token_embd.weight", a, a + chunk).T for a in range(0, rows, chunk)]
        return self.softcap * np.tanh(np.concatenate(out, axis=-1) / self.softcap)

    def forward(self, ids, note=lambda name, value: None, layers=None, cache=None, last_only=False):
        """Logits for every token in ids. With `layers`, stop early and return the vectors instead.

        With `cache`, ids continue the tokens already in it. With `last_only`, give logits for the
        last token only. Layers 15-34 then run on that one row: they store nothing for later tokens.
        """
        cache = Cache() if cache is None else cache
        positions = cache.seen + np.arange(len(ids))
        cache.seen += len(ids)
        x, ple = self.embed(ids)
        note("inp_scaled", x)
        note("inp_per_layer", ple)
        for i in range(self.n_layers if layers is None else layers):
            if last_only and i == self.n_own_kv:
                x, ple, positions = x[-1:], ple[-1:], positions[-1:]
            x = self.layer(i, x, ple[:, i], positions, cache, lambda name, v: note(f"{name}-{i}", v))
        if layers is not None:
            return x
        x = rms_norm(x, self.w("output_norm"))
        note("result_norm", x)
        out = self.logits(x)
        note("result_output", out)
        return out

    def generate(self, ids, count):
        """Yield up to `count` tokens, always taking the likeliest one. Stops when the answer ends."""
        cache = Cache()
        end = [self.g.meta[f"tokenizer.ggml.{name}_token_id"] for name in ("eos", "eot")]
        for _ in range(count):
            token = int(self.forward(ids, cache=cache, last_only=True)[-1].argmax())
            if token in end:
                return
            yield token
            ids = [token]                              # everything before it is in the cache

    def text(self, token):
        return self.g.meta["tokenizer.ggml.tokens"][token].replace("\u2581", " ")


if __name__ == "__main__":
    model, prompt = Gemma(sys.argv[1]), [int(a) for a in sys.argv[3:]]
    print("".join(map(model.text, prompt)), end="", flush=True)
    for token in model.generate(prompt, int(sys.argv[2])):
        print(model.text(token), end="", flush=True)
    print()
