"""The small model that guesses Gemma's next tokens, in plain NumPy. For checking the engine's version.

It has 4 layers of width 256 and no cache of its own: its queries read the main model's keys and
values. Its input is the newest token's embedding next to the main model's final vector for the token before.
"""
import numpy as np

from gemma import gelu, rms_norm, rope, softmax
from gguf_reader import GGUF
from q4_0 import load


class Drafter:
    def __init__(self, path, main):
        self.g, self.main = GGUF(path), main
        m = lambda key: self.g.meta["gemma4-assistant." + key]
        self.n_layers, self.heads = m("block_count"), m("attention.head_count")
        self.sliding, self.window = m("attention.sliding_window_pattern"), m("attention.sliding_window")
        self.base = {True: m("rope.freq_base_swa"), False: m("rope.freq_base")}
        self.divisor = {True: 1.0, False: self.w("rope_freqs")}

    def w(self, name):
        return load(self.g, name + ".weight")

    def attention(self, i, h, position, cache):
        """What the main model stored about the earlier tokens. The newest one is not in there yet."""
        kind = self.sliding[i]
        source = max(j for j in range(self.main.n_own_kv) if self.main.sliding[j] == kind)
        positions, k, v = cache.layers[source]
        if kind:
            near = position - positions < self.window
            k, v = k[near], v[near]
        q = rms_norm((h @ self.w(f"blk.{i}.attn_q").T).reshape(1, self.heads, -1), self.w(f"blk.{i}.attn_q_norm"))
        q = rope(q, np.array([position]), self.base[kind], self.divisor[kind])[0]
        return (softmax(q @ k.T) @ v).reshape(1, -1) @ self.w(f"blk.{i}.attn_output").T

    def draft(self, token, final, cache, count):
        """Guess `count` tokens after `token`. Yields the scores behind each guess."""
        for _ in range(count):
            e = self.main.rows("token_embd", [token]) * np.float32(self.main.d**0.5)
            x = np.concatenate([e, final], axis=-1) @ self.w("nextn.pre_projection").T
            for i in range(self.n_layers):
                norm = lambda name, v: rms_norm(v, self.w(f"blk.{i}.{name}"))
                x = x + norm("post_attention_norm", self.attention(i, norm("attn_norm", x), cache.seen, cache))
                h = norm("ffn_norm", x)
                h = gelu(h @ self.w(f"blk.{i}.ffn_gate").T) * (h @ self.w(f"blk.{i}.ffn_up").T)
                x = (x + norm("post_ffw_norm", h @ self.w(f"blk.{i}.ffn_down").T)) * self.w(f"blk.{i}.layer_output_scale")
            x = rms_norm(x, self.w("output_norm"))
            scores = (x @ self.w("token_embd").T)[0]
            yield scores
            # the next guess builds on this one: its token, and a stand-in for the main model's final vector
            token, final = int(scores.argmax()), x @ self.w("nextn.post_projection").T
