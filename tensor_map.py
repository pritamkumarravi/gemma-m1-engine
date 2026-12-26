"""Derive every tensor Gemma 4 E2B should have from its metadata, then check the file.

Shapes are NumPy order, (outputs, inputs), so a weight is used as  y = W @ x.
Usage: python tensor_map.py model.gguf
"""
import sys
from collections import defaultdict

from gguf_reader import GGUF


def expected_tensors(meta):
    """Return {tensor name: (shape, group)} for the whole model."""
    m = lambda key: meta["gemma4." + key]
    n_layers = m("block_count")
    d = m("embedding_length")
    ple = m("embedding_length_per_layer_input")
    heads, kv_heads = m("attention.head_count"), m("attention.head_count_kv")
    sliding = m("attention.sliding_window_pattern")
    n_own_kv = n_layers - m("attention.shared_kv_layers")
    vocab = len(meta["tokenizer.ggml.tokens"])

    out = {
        "token_embd.weight": ((vocab, d), "embedding / output head"),
        "per_layer_token_embd.weight": ((vocab, n_layers * ple), "per-layer table"),
        "per_layer_model_proj.weight": ((n_layers * ple, d), "per-layer input"),
        "per_layer_proj_norm.weight": ((ple,), "norms and scalars"),
        "rope_freqs.weight": ((m("attention.key_length") // 2,), "norms and scalars"),
        "output_norm.weight": ((d,), "norms and scalars"),
    }
    for i in range(n_layers):
        head = m("attention.key_length_swa") if sliding[i] else m("attention.key_length")
        ff = m("feed_forward_length")[i]
        layer = {
            "attn_norm": ((d,), "norms and scalars"),
            "attn_q": ((heads * head, d), "attention"),
            "attn_q_norm": ((head,), "norms and scalars"),
            "attn_output": ((d, heads * head), "attention"),
            "post_attention_norm": ((d,), "norms and scalars"),
            "ffn_norm": ((d,), "norms and scalars"),
            "ffn_gate": ((ff, d), "MLP"),
            "ffn_up": ((ff, d), "MLP"),
            "ffn_down": ((d, ff), "MLP"),
            "post_ffw_norm": ((d,), "norms and scalars"),
            "inp_gate": ((ple, d), "per-layer input"),
            "proj": ((d, ple), "per-layer input"),
            "post_norm": ((d,), "norms and scalars"),
            "layer_output_scale": ((1,), "norms and scalars"),
        }
        if i < n_own_kv:
            layer["attn_k"] = ((kv_heads * head, d), "attention")
            layer["attn_v"] = ((kv_heads * head, d), "attention")
            layer["attn_k_norm"] = ((head,), "norms and scalars")
        for name, spec in layer.items():
            out[f"blk.{i}.{name}.weight"] = spec
    return out


def kv_source(meta):
    """For each layer, the layer whose K/V cache it reads."""
    sliding = meta["gemma4.attention.sliding_window_pattern"]
    n_own = len(sliding) - meta["gemma4.attention.shared_kv_layers"]
    last = {sliding[i]: i for i in range(n_own)}   # last owner of each kind
    return [i if i < n_own else last[sliding[i]] for i in range(len(sliding))]


def check(g):
    """Return a list of problems; empty means every tensor is accounted for."""
    want = expected_tensors(g.meta)
    problems = [f"missing: {n}" for n in want.keys() - g.tensors.keys()]
    problems += [f"unexpected: {n}" for n in g.tensors.keys() - want.keys()]
    for name in want.keys() & g.tensors.keys():
        t = g.tensors[name]
        if t.shape != want[name][0]:
            problems.append(f"{name}: expected {want[name][0]}, file has {t.shape}")
        if t.offset + t.nbytes > len(g.buf):
            problems.append(f"{name}: runs past the end of the file")
    return sorted(problems)


if __name__ == "__main__":
    g = GGUF(sys.argv[1])
    problems = check(g)
    if problems:
        sys.exit("\n".join(problems))
    print(f"OK: all {len(g.tensors)} tensors present, no extras, all shapes match\n")

    print("KV source of layers 15-34:", kv_source(g.meta)[15:], "\n")

    # Bytes one decoded token must read. The per-layer table is a lookup:
    # one row, not the whole table. Everything else is read in full.
    size = defaultdict(int)
    for name, (_, group) in expected_tensors(g.meta).items():
        size[group] += g.tensors[name].nbytes
    table = g.tensors["per_layer_token_embd.weight"]
    read = dict(size)
    read["per-layer table"] = table.nbytes // table.shape[0]
    total = sum(read.values())
    print(f"{'group':26}{'in file MB':>12}{'read/token MB':>15}{'share':>8}")
    for group in sorted(size, key=read.get, reverse=True):
        print(f"{group:26}{size[group]/1e6:12.1f}{read[group]/1e6:15.1f}{read[group]/total:8.1%}")
    print(f"{'total':26}{sum(size.values())/1e6:12.1f}{total/1e6:15.1f}")
