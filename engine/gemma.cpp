#include "gemma.h"
#include <arm_neon.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>

using std::string, std::to_string, std::vector;

static void need(bool ok, const string & what) {
    if (!ok) { fprintf(stderr, "gemma: %s\n", what.c_str()); exit(1); }
}

// One row of a Q4_0 table, scaled. See kernels.metal for the block layout.
static void read_row(const char * table, size_t cols, size_t row, float scale, float * out) {
    const char * p = table + row * (cols / 32 * 18);
    for (size_t b = 0; b < cols; b += 32, p += 18) {
        __fp16 step;
        memcpy(&step, p, 2);
        for (int j = 0; j < 16; ++j) {
            const auto byte = uint8_t(p[2 + j]);
            out[b + j]      = float((byte & 15) - 8) * float(step) * scale;
            out[b + j + 16] = float((byte >> 4) - 8) * float(step) * scale;
        }
    }
}

// Position of the largest value; the first one, if several are equal. n is a multiple of 64.
// Finds which group of 64 holds it, comparing 16 values at a time, then looks inside that group.
static int largest(const float * v, size_t n) {
    float best = -INFINITY;
    size_t group = 0;
    for (size_t i = 0; i < n; i += 64) {
        float32x4_t m[4];
        for (int j = 0; j < 4; ++j) m[j] = vld1q_f32(v + i + 4 * j);
        for (int k = 16; k < 64; k += 16)
            for (int j = 0; j < 4; ++j) m[j] = vmaxq_f32(m[j], vld1q_f32(v + i + k + 4 * j));
        const float top = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
        if (top > best) { best = top; group = i; }
    }
    return std::max_element(v + group, v + group + 64) - v;
}

Gemma::Gemma(const string & model, const string & kernels, int context, int batch, bool kv16, const string & drafter, bool keep_all)
    : main(model), batch(batch), kv16(kv16) {
    const GGUF & file = main.file;
    for (auto & t : file.tensors) by_name[t.name] = {&t, &main};
    auto number = [&](const string & key) {
        const auto it = file.meta.find("gemma4." + key);
        need(it != file.meta.end() && std::holds_alternative<double>(it->second), "the model has no number " + key);
        return std::get<double>(it->second);
    };
    n_layers = number("block_count");
    n_own_kv = n_layers - int(number("attention.shared_kv_layers"));
    d = number("embedding_length");
    ple = number("embedding_length_per_layer_input");
    heads = number("attention.head_count");
    eps = number("attention.layer_norm_rms_epsilon");
    softcap = number("final_logit_softcapping");
    const auto words = file.meta.find("tokenizer.ggml.tokens");
    need(words != file.meta.end() && std::holds_alternative<vector<string>>(words->second), "the model has no vocabulary");
    vocabulary = &std::get<vector<string>>(words->second);
    need(vocabulary->size() % 64 == 0 && vocabulary->size() == tensor("token_embd").rows(), "unexpected vocabulary size");
    for (auto key : {"tokenizer.ggml.eos_token_id", "tokenizer.ggml.eot_token_id"})
        if (const auto it = file.meta.find(key); it != file.meta.end()) end_tokens.push_back(std::get<double>(it->second));
    const int window = number("attention.sliding_window");
    const auto pattern = file.meta.find("gemma4.attention.sliding_window_pattern");
    need(pattern != file.meta.end() && std::holds_alternative<vector<double>>(pattern->second), "no sliding-window pattern");
    for (double s : std::get<vector<double>>(pattern->second)) sliding.push_back(s != 0);
    need(int(sliding.size()) == n_layers && batch > 0 && context >= batch, "bad settings");

    std::ifstream f(kernels);
    need(bool(f), "cannot read " + kernels);
    std::stringstream source;
    source << f.rdbuf();

    // A sliding layer must keep the window, plus the new tokens written before the oldest of them reads.
    kinds[0] = {int(number("attention.key_length")), context, context, {}, {}, {}, {}, {}, {}, {}};
    kinds[1] = {int(number("attention.key_length_swa")), window, keep_all ? context : std::min(context, window + batch), {}, {}, {}, {}, {}, {}, {}};
    for (int s : {0, 1}) {
        auto & kind = kinds[s];
        kind.freq = frequencies(main, "", s, kind.head);
        const auto library = gpu::compile(source.str(), {{"R", 1}, {"H", kind.head}, {"D", d}, {"KV16", kv16}});
        kind.norm_turn = gpu::kernel(library, "norm_turn");
        kind.norm_turn_store = kv16 ? gpu::kernel(library, "norm_turn_store") : kind.norm_turn;
        kind.attend_many = gpu::kernel(library, "attend_many");
        kind.attend_split = gpu::kernel(library, "attend_split");
        kind.attend_join = gpu::kernel(library, "attend_join");
        need(std::min(kind.attend_split.max_threads, kind.attend_many.max_threads) >= 256, "attention does not fit this GPU");
        kind.turn = gpu::alloc(size_t(batch) * kind.head * 4);
    }
    for (int r = 1; r <= 3; ++r) {
        const auto library = gpu::compile(source.str(), {{"R", r}, {"H", 256}, {"D", d}, {"KV16", kv16}});
        mul_kernels[r] = gpu::kernel(library, "mul");
        need(mul_kernels[r].max_threads >= 128, "the multiply does not fit this GPU");
        if (r == 1) {
            mul_tiles = gpu::kernel(library, "mul_tiles");
            need(mul_tiles.max_threads >= 128, "the multiply does not fit this GPU");
            mul_many = gpu::kernel(library, "mul_many");
            need(mul_many.max_threads >= 128, "the multiply does not fit this GPU");
            norm_kernel = gpu::kernel(library, "norm");
            norm_store_kernel = kv16 ? gpu::kernel(library, "norm_store") : norm_kernel;
            residual_kernel = gpu::kernel(library, "residual");
            gate_kernel = gpu::kernel(library, "gate");
            add_kernel = gpu::kernel(library, "add");
            copy_kernel = gpu::kernel(library, "copy");
        }
    }

    size_t wide = 0;                     // the widest MLP
    for (int i = 0; i < n_layers; ++i) wide = std::max(wide, tensor("blk." + to_string(i) + ".ffn_gate").rows());
    auto rows = [&](size_t width) { return gpu::alloc(batch * width * 4); };
    x = rows(d); h = rows(d); a = rows(std::max<size_t>(wide, ple * n_layers)); b = rows(wide);
    q = rows(heads * kinds[0].head); k = rows(kinds[0].head); v = rows(kinds[0].head);
    per_layer = rows(ple * n_layers);
    other = {rows(d), rows(ple * n_layers), gpu::alloc(4), {gpu::alloc(kinds[0].turn.size), gpu::alloc(kinds[1].turn.size)}};
    ones = gpu::alloc(kinds[0].head * 4);
    std::fill_n(reinterpret_cast<float *>(ones.data), kinds[0].head, 1.0f);
    for (int i = 0; i < n_own_kv; ++i) {
        const size_t size = size_t(kinds[sliding[i]].slots) * kinds[sliding[i]].head * (kv16 ? 2 : 4);
        keys.push_back(gpu::alloc(size));
        values.push_back(gpu::alloc(size));
    }
    attend_parts = gpu::alloc(size_t(chunks) * few * heads * kinds[0].head * 4);
    attend_tops = gpu::alloc(size_t(chunks) * few * heads * 8);
    last_where = gpu::alloc(4);
    for (int s : {0, 1}) last_turn[s] = gpu::alloc(kinds[s].head * 4);
    logits = gpu::alloc((max_drafts + 1) * vocabulary->size() * 4);
    zero = gpu::alloc(4);
    where = gpu::alloc(4);
    if (!drafter.empty()) open_drafter(drafter, source.str());
}

const Gemma::Found & Gemma::find(const string & name) const {
    const auto it = by_name.find(name + ".weight");
    need(it != by_name.end(), "the model has no " + name);
    return it->second;
}

const float * Gemma::floats(const string & name) const {
    const auto & f = find(name);
    need(f.tensor->type == 0, name + " has an unexpected type");
    return reinterpret_cast<const float *>(f.source->file.data + f.tensor->offset);
}

// How far RoPE turns each pair per position. Global layers divide by a stored factor, which is
// so large for three quarters of the pairs that those stay still.
vector<double> Gemma::frequencies(const Source & s, const string & prefix, bool sliding, int head) const {
    const auto & meta = s.file.meta;
    const auto it = meta.find((prefix.empty() ? "gemma4." : "gemma4-assistant.") + string(sliding ? "rope.freq_base_swa" : "rope.freq_base"));
    need(it != meta.end() && std::holds_alternative<double>(it->second), "no RoPE base");
    const int half = head / 2;
    vector<double> f;
    for (int j = 0; j < half; ++j) f.push_back(1 / pow(std::get<double>(it->second), double(j) / half));
    if (!sliding) {
        need(int(tensor(prefix + "rope_freqs").cols()) == half, "unexpected rope_freqs");
        for (int j = 0; j < half; ++j) f[j] /= floats(prefix + "rope_freqs")[j];
    }
    return f;
}

void Gemma::set_turn(const vector<double> & freq, int at, float * row) const {
    for (size_t j = 0; j < freq.size(); ++j) {
        const double angle = double(at) * freq[j];              // needs double: large positions
        row[j] = cos(angle);
        row[j + freq.size()] = sin(angle);
    }
}

// ---- single steps ----

bool Gemma::start(const gpu::Kernel & k) {
    if (only_mul) return false;
    pass->use(k);
    return true;
}

void Gemma::mul(const string & name, const gpu::Buffer & in, const gpu::Buffer & out, int n, size_t in_row, size_t out_floats) {
    const auto & t = tensor(name);
    need(t.type == 2 && t.rows() % 32 == 0, name + " has an unexpected type or shape");
    for (int done = 0; done < n;) {      // as many tokens as possible share one read of the weights
        const int left = n - done, r = std::min(left, 32);
        const uint32_t args[] = {uint32_t(t.rows()), uint32_t(t.cols()), uint32_t(r)};
        const size_t from = (in_row + done) * t.cols() * 4, to = (out_floats + done * t.rows()) * 4;
        pass->use(r > 8 ? mul_many : r > 3 ? mul_tiles : mul_kernels[r]);
        if (r > 3) pass->scratch(0, 4 * (r > 8 ? 8 : 4) * 32 * 8);       // 4 SIMD groups x tiles x lanes x 2 floats
        pass->bytes(0, args, sizeof args);
        bind(1, find(name));
        pass->buffer(2, in, from);
        pass->buffer(3, out, to);
        pass->dispatch(t.rows() / (r > 3 && r <= 8 ? 32 : 16), 128);
        done += r;
    }
}

void Gemma::bind_gain(int index, const string & name, size_t width) {
    const auto & t = tensor(name);
    need(t.type == 0 && t.cols() == width, name + " has an unexpected type or shape");
    bind(index, find(name));
}

void Gemma::bind(int index, const Found & f) { f.source->weights.bind(*pass, index, *f.tensor); }

void Gemma::norm(const string & gain, const gpu::Buffer & in, const gpu::Buffer & out, size_t vectors, uint32_t width,
                 float eps_scale) {
    if (!start(norm_kernel)) return;
    const struct { uint32_t width; float eps; uint32_t slots; } args = {width, eps * eps_scale, UINT32_MAX};
    pass->bytes(0, &args, sizeof args);
    bind_gain(1, gain, width);
    pass->buffer(2, in);
    pass->buffer(3, out);
    pass->buffer(5, zero);
    pass->dispatch(vectors, 32);
}

// Normalise values, which have no gain, straight into the cache.
void Gemma::norm_store(const gpu::Buffer & in, const gpu::Buffer & cache, size_t vectors, uint32_t width, Place to) {
    if (!start(norm_store_kernel)) return;
    const struct { uint32_t width; float eps; uint32_t slots; } args = {width, eps, to.slots};
    pass->bytes(0, &args, sizeof args);
    pass->buffer(1, ones);
    pass->buffer(2, in);
    pass->buffer(3, cache);
    pass->buffer(5, where);
    pass->dispatch(vectors, 32);
}

void Gemma::norm_turn(const Kind & kind, const string & gain, const gpu::Buffer & in, const gpu::Buffer & out, uint32_t heads,
                      int n, const gpu::Buffer & turn, Place to) {
    const bool cache = to.slots != UINT32_MAX;
    if (!start(cache ? kind.norm_turn_store : kind.norm_turn)) return;
    const struct { uint32_t heads; float eps; uint32_t slots; } args = {heads, eps, to.slots};
    pass->bytes(0, &args, sizeof args);
    bind_gain(1, gain, kind.head);
    pass->buffer(2, in);
    pass->buffer(3, out);
    pass->buffer(4, turn);
    pass->buffer(5, cache ? where : zero);
    pass->dispatch(size_t(n) * heads, 32);
}

// x = (x + norm(h)) * scale, then h = norm(x) unless next_gain is empty.
void Gemma::residual(const gpu::Kernel & kernel, const string & gain, const string & next_gain, const gpu::Buffer & h,
                     const gpu::Buffer & x, float scale, uint32_t width, int n) {
    if (!start(kernel)) return;
    const struct { float eps, scale; uint32_t more; } args = {eps, scale, !next_gain.empty()};
    pass->bytes(0, &args, sizeof args);
    bind_gain(1, gain, width);
    pass->buffer(2, h);
    pass->buffer(3, x);
    bind_gain(4, next_gain.empty() ? gain : next_gain, width);
    pass->dispatch(n, 32);
}

// What each query finds in the cache of layer `from`.
void Gemma::attend(const Kind & kind, const gpu::Buffer & q, int from, const gpu::Buffer & out, uint32_t heads, int n,
                   const gpu::Buffer & at, bool skip_self) {
    const bool split = n <= few;
    if (!start(split ? kind.attend_split : kind.attend_many)) return;
    const uint32_t args[] = {uint32_t(kind.window), uint32_t(kind.slots), heads, skip_self, uint32_t(n)};
    pass->bytes(0, args, sizeof args);
    pass->buffer(2, q);
    pass->buffer(3, keys[from]);
    pass->buffer(4, values[from]);
    pass->buffer(5, split ? attend_parts : out);
    pass->buffer(6, at);
    pass->buffer(7, attend_tops);
    pass->dispatch(split ? chunks * n : n, 256);
    if (!split) return;
    pass->wait();
    pass->use(kind.attend_join);
    pass->bytes(0, args, sizeof args);
    pass->buffer(2, attend_parts);
    pass->buffer(5, out);
    pass->buffer(7, attend_tops);
    pass->dispatch(size_t(n) * heads, kind.head / 4);
}

void Gemma::gate(const gpu::Buffer & a, At b, uint32_t b_stride, const gpu::Buffer & out, uint32_t width, int n) {
    if (!start(gate_kernel)) return;
    const uint32_t args[] = {width, b_stride};
    pass->bytes(0, args, sizeof args);
    pass->buffer(2, a);
    pass->buffer(3, b.buffer, b.floats * 4);
    pass->buffer(4, out);
    pass->dispatch(size_t(n) * width / 128, 32);
}

void Gemma::add(const gpu::Buffer & a, const gpu::Buffer & b, const gpu::Buffer & out, float scale, uint32_t width, int n) {
    if (!start(add_kernel)) return;
    pass->bytes(0, &scale, sizeof scale);
    pass->buffer(2, a);
    pass->buffer(3, b);
    pass->buffer(4, out);
    pass->dispatch(size_t(n) * width / 128, 32);
}

void Gemma::tell(const string & name, const gpu::Buffer & b, size_t tokens, size_t width, Place from, bool half) {
    if (!note) return;
    spent += pass->run();                // finish the work so far, so the CPU can read the result
    vector<float> rows;                  // in order, wherever they are stored
    for (size_t i = 0; i < tokens; ++i) {
        const size_t at = (from.first + i) % from.slots * width;
        if (half) { auto p = reinterpret_cast<const __fp16 *>(b.data) + at; rows.insert(rows.end(), p, p + width); }
        else { auto p = reinterpret_cast<const float *>(b.data) + at; rows.insert(rows.end(), p, p + width); }
    }
    note(name, rows.data(), tokens, width);
    pass = std::make_unique<gpu::Pass>(overlap);
}

// ---- the model ----
//
// Kernels between two calls of pass->wait() may run at the same time, so none of them may use
// a result of another. Each function starts and ends with everything before it finished.

void Gemma::prepare(const vector<int> & tokens) {
    const GGUF & file = main.file;
    position = seen;
    *reinterpret_cast<uint32_t *>(where.data) = position;
    const auto & embd = tensor("token_embd"), & table = tensor("per_layer_token_embd");
    need(embd.type == 2 && table.type == 2, "unexpected table type");
    for (size_t t = 0; t < tokens.size(); ++t) {
        need(tokens[t] >= 0 && size_t(tokens[t]) < embd.rows(), "no such token: " + to_string(tokens[t]));
        read_row(file.data + embd.offset, d, tokens[t], sqrtf(d), reinterpret_cast<float *>(x.data) + t * d);
        read_row(file.data + table.offset, table.cols(), tokens[t], sqrtf(ple), reinterpret_cast<float *>(per_layer.data) + t * table.cols());
        for (auto & kind : kinds) {
            set_turn(kind.freq, seen + int(t), reinterpret_cast<float *>(kind.turn.data) + t * kind.head);
        }
    }
}

// Half of a token's per-layer input depends only on the token, half on its embedding.
void Gemma::per_layer_inputs(int n) {
    mul("per_layer_model_proj", x, a, n);
    pass->wait();
    // gemma.py divides by sqrt(d) before this norm. The norm undoes that, except for its eps,
    // which is not small next to these values, so multiply eps by d instead.
    norm("per_layer_proj_norm", a, a, size_t(n) * n_layers, ple, d);
    pass->wait();
    add(a, per_layer, per_layer, sqrtf(0.5f), ple * n_layers, n);
    pass->wait();
}

string Gemma::gain_after(int i) const {
    return i + 1 < n_layers ? "blk." + to_string(i + 1) + ".attn_norm" : "output_norm";
}

void Gemma::layer(int i, int n) {
    const string p = "blk." + to_string(i) + ".", id = "-" + to_string(i);
    const auto & kind = kinds[sliding[i]];
    const int H = kind.head;
                                                                tell("attn_norm" + id, h, n, d);
    // 1. attention: tokens exchange information
    int from = i;                        // whose keys and values to read
    const bool own = i < n_own_kv;
    // Of a prompt's tokens, the layers that follow the last cache need only its keys and values.
    const bool only_kv = reading && i == n_own_kv - 1;
    if (!only_kv) mul(p + "attn_q", h, q, n);
    if (own) {
        mul(p + "attn_k", h, k, n);
        mul(p + "attn_v", h, v, n);
    }
    pass->wait();
    if (!only_kv) norm_turn(kind, p + "attn_q_norm", q, q, heads, n, alone ? last_turn[sliding[i]] : kind.turn); tell("Qcur_pos" + id, q, n, heads * H);
    if (own) {
        const Place cache = {uint32_t(position), uint32_t(kind.slots)};
        norm_turn(kind, p + "attn_k_norm", k, keys[i], 1, n, kind.turn, cache);
                                                                tell("Kcur_pos" + id, keys[i], n, H, cache, kv16);
        norm_store(v, values[i], n, H, cache);                  tell("Vcur_normed" + id, values[i], n, H, cache, kv16);
    } else {
        from = n_own_kv - 1;
        while (sliding[from] != sliding[i]) --from;
    }
    pass->wait();
    if (only_kv) return;
    attend(kind, q, from, a, heads, n, alone ? last_where : where, false);
    pass->wait();
    mul(p + "attn_output", a, h, n);
    pass->wait();
    residual(residual_kernel, p + "post_attention_norm", p + "ffn_norm", h, x, 1, d, n);
                                                                tell("attn_out" + id, x, n, d);
    pass->wait();

    // 2. MLP: each token on its own
    const uint32_t wide = tensor(p + "ffn_gate").rows();
                                                                tell("ffn_norm" + id, h, n, d);
    mul(p + "ffn_gate", h, a, n);
    mul(p + "ffn_up", h, b, n);
    pass->wait();
    gate(a, {b}, wide, a, wide, n);
    pass->wait();
    mul(p + "ffn_down", a, h, n);                               tell("ffn_out" + id, h, n, d);
    pass->wait();
    residual(residual_kernel, p + "post_ffw_norm", "", h, x, 1, d, n);
                                                                tell("pe_in" + id, x, n, d);
    pass->wait();

    // 3. per-layer input: this layer's own 256 numbers for each token
    mul(p + "inp_gate", x, a, n);
    pass->wait();
    gate(a, {per_layer, size_t(i) * ple}, ple * n_layers, a, ple, n);
    pass->wait();
    mul(p + "proj", a, h, n);
    pass->wait();
    residual(residual_kernel, p + "post_norm", gain_after(i), h, x, *floats(p + "layer_output_scale"), d, n);
                                                                tell("l_out" + id, x, n, d);
    pass->wait();
}

// Compare the final vectors, already normalised in h, of the last `rows` tokens with every vocabulary entry.
void Gemma::score(int n, int rows) {
    const auto & t = tensor("token_embd");
    need(rows <= max_drafts + 1, "too many rows to score");
                                                                tell("result_norm", h, rows, d, {uint32_t(n - rows)});
    mul("token_embd", h, logits, rows, n - rows);                        tell("result_output", logits, rows, t.rows());
}

void Gemma::encode(int n, int layers, int score_rows) {
    pass = std::make_unique<gpu::Pass>(overlap);
    tell("inp_scaled", x, n, d);
    norm("blk.0.attn_norm", x, h, n, d);                        // alongside the first step of per_layer_inputs
    per_layer_inputs(n);                                        tell("inp_per_layer", per_layer, n, ple * n_layers);
    for (int i = 0; i < layers; ++i) layer(i, n);
    if (score_rows) score(n, score_rows);
}

double Gemma::forward(const vector<int> & tokens, int layers, int score_rows) {
    const int n = tokens.size();
    need(n > 0 && n <= batch, "between 1 and " + to_string(batch) + " tokens at a time");
    need(seen + n <= kinds[0].slots, "the context is full");
    need(layers >= 0 && layers <= n_layers, "no such layer");
    need(score_rows >= 0 && score_rows <= n && (!score_rows || layers == n_layers), "cannot score that");
    prepare(tokens);
    spent = 0;
    const bool writing = layers == n_layers && score_rows == n && !note;       // as opposed to reading a prompt
    if (writing && ahead && ahead_rows == n) pass = std::move(ahead);
    else encode(n, layers, score_rows);
    const auto running = std::move(pass);
    running->start();
    seen += n;
    final_row = n - 1;
    // The commands are the same for every token and position. So write the next passes now, while the
    // GPU is busy, instead of keeping it waiting later.
    if (writing) {
        const int rows = small && n > 1 ? planned + 1 : n;
        encode(rows, layers, rows);
        ahead = std::move(pass);
        ahead_rows = rows;
        if (rows > 1) {
            encode_draft(planned);
            ahead_draft = std::move(pass);
            ahead_drafts = planned;
        }
    }
    spent += running->finish();
    return spent;
}

// The last part of a prompt. Every token goes through the layers that have a cache, but only the last
// one has to go through the rest. It moves to row 0 for that.
void Gemma::encode_last(int n) {
    const int last = seen + n - 1;
    *reinterpret_cast<uint32_t *>(last_where.data) = last;
    for (int s : {0, 1}) set_turn(kinds[s].freq, last, reinterpret_cast<float *>(last_turn[s].data));
    encode(n, n_own_kv, 0);
    if (n > 1) {
        const std::pair<const gpu::Buffer *, size_t> rows[] = {{&x, d}, {&h, d}, {&per_layer, size_t(ple) * n_layers}};
        for (auto [b, width] : rows) {
            pass->use(copy_kernel);
            pass->buffer(0, *b, (n - 1) * width * 4);
            pass->buffer(1, *b);
            pass->dispatch(width / 128, 32);
        }
        pass->wait();
    }
    alone = true;
    for (int i = n_own_kv; i < n_layers; ++i) layer(i, 1);
    score(1, 1);
    alone = false;
    final_row = 0;
}

// Read a prompt: put its tokens into the cache and score what follows the last one. The CPU prepares each batch while the GPU runs the one before,
// so there are two sets of input buffers, used in turn.
void Gemma::read(const vector<int> & tokens) {
    need(!note, "read() does not report results");
    need(seen + tokens.size() <= size_t(kinds[0].slots), "the context is full");
    std::unique_ptr<gpu::Pass> running;
    bool swapped = false;
    auto swap = [&] {
        std::swap(x, other.x);
        std::swap(per_layer, other.per_layer);
        std::swap(where, other.where);
        for (int s : {0, 1}) std::swap(kinds[s].turn, other.turn[s]);
        swapped = !swapped;
    };
    for (size_t i = 0; i < tokens.size(); i += batch) {
        if (i) swap();
        const vector<int> part(tokens.begin() + i, tokens.begin() + std::min(i + batch, tokens.size()));
        prepare(part);
        reading = i + batch < tokens.size();
        if (reading) encode(part.size(), n_own_kv, 0); else encode_last(part.size());
        if (running) gpu_ms += running->finish();
        running = std::move(pass);
        running->start();
        seen += part.size();
    }
    if (running) gpu_ms += running->finish();
    if (swapped) swap();                 // passes written early expect the first set
}

int Gemma::next(const vector<int> & tokens) {
    need(!tokens.empty(), "no tokens");
    planned = few_drafts;                // a new text: start carefully, as if 3 of 5 guesses had landed
    landed = 3, tried = 5;
    if (tokens.size() == 1) gpu_ms += forward(tokens, n_layers, 1); else read(tokens);
    // The model also squashes its scores with softcap * tanh(score / softcap). That keeps their order,
    // so it cannot change which one is largest.
    return pick(scores());
}

int Gemma::pick(const float * s) const { return choose ? choose(s, n_words()) : largest(s, n_words()); }

void Gemma::rewind(int to) {
    const auto & s = kinds[1];           // a sliding layer needs the window before `to`, which may be overwritten by now
    need(to >= 0 && to <= seen && (to == 0 || seen - to + max_drafts <= s.slots - s.window || seen <= s.slots), "cannot go back that far");
    seen = to;
}

float Gemma::squash(float score) const { return softcap * tanhf(score / softcap); }

// ---- drafting ----

void Gemma::open_drafter(const string & path, const string & source) {
    small = std::make_unique<Source>(path);
    for (auto & t : small->file.tensors) by_name["mtp." + t.name] = {&t, small.get()};
    const auto & meta = small->file.meta;
    auto number = [&](const string & key) {
        const auto it = meta.find("gemma4-assistant." + key);
        need(it != meta.end() && std::holds_alternative<double>(it->second), "the drafter has no number " + key);
        return std::get<double>(it->second);
    };
    small_d = number("embedding_length");
    small_heads = number("attention.head_count");
    small_layers = number("block_count");
    const auto pattern = meta.find("gemma4-assistant.attention.sliding_window_pattern");
    need(pattern != meta.end() && std::holds_alternative<vector<double>>(pattern->second), "the drafter has no sliding-window pattern");
    for (double s : std::get<vector<double>>(pattern->second)) small_sliding.push_back(s != 0);
    need(int(small_sliding.size()) == small_layers && int(number("embedding_length_out")) == d
         && int(number("attention.key_length_swa")) == kinds[1].head && int(number("attention.key_length")) == kinds[0].head
         && tensor("mtp.token_embd").rows() == vocabulary->size() && vocabulary->size() == 262144
         && float(number("attention.layer_norm_rms_epsilon")) == eps, "the drafter does not fit the main model");

    const auto library = gpu::compile(source, {{"R", 1}, {"H", 256}, {"D", small_d}, {"KV16", kv16}});
    small_residual = gpu::kernel(library, "residual");
    lookup_kernel = gpu::kernel(library, "lookup");
    pick_kernel = gpu::kernel(library, "pick");
    pick_best_kernel = gpu::kernel(library, "pick_best");
    const size_t wide = tensor("mtp.blk.0.ffn_gate").rows();
    d_in = gpu::alloc(2 * d * 4);
    d_x = gpu::alloc(small_d * 4);
    d_h = gpu::alloc(small_d * 4);
    d_q = gpu::alloc(small_heads * kinds[0].head * 4);
    d_a = gpu::alloc(std::max<size_t>(wide, small_heads * kinds[0].head) * 4);
    d_b = gpu::alloc(wide * 4);
    d_logits = gpu::alloc(vocabulary->size() * 4);
    d_best = gpu::alloc(64 * 8);
    d_tokens = gpu::alloc((max_drafts + 1) * 4);
    d_where = gpu::alloc(4);
    for (int s : {0, 1}) {
        small_freq[s] = frequencies(*small, "mtp.", s, kinds[s].head);
        d_turn[s] = gpu::alloc(kinds[s].head * 4);
    }
}

// All the drafts of a round in one pass: the GPU picks each token and looks up its embedding itself.
// The drafter has no cache. It reads the main model's, always from the same position.
void Gemma::encode_draft(int drafts) {
    pass = std::make_unique<gpu::Pass>(overlap);
    for (int j = 0; j < drafts; ++j) {
        const string step = "-" + to_string(j);
        // the input: the newest token's embedding, next to the final vector of the token before it
        const struct { uint32_t cols; float scale; } args = {uint32_t(d), sqrtf(d)};
        pass->use(lookup_kernel);
        pass->bytes(0, &args, sizeof args);
        bind(1, find("token_embd"));
        pass->buffer(2, d_tokens, j * 4);
        pass->buffer(3, d_in);
        pass->dispatch(d / 32, 32);
        pass->wait();
        mul("mtp.nextn.pre_projection", d_in, d_x, 1);
        pass->wait();
        norm("mtp.blk.0.attn_norm", d_x, d_h, 1, small_d);
        pass->wait();
        for (int i = 0; i < small_layers; ++i) {
            const string p = "mtp.blk." + to_string(i) + ".";
            const bool s = small_sliding[i];
            int from = n_own_kv - 1;     // the main model's last layer of the same kind that has a cache
            while (sliding[from] != s) --from;
            mul(p + "attn_q", d_h, d_q, 1);
            pass->wait();
            norm_turn(kinds[s], p + "attn_q_norm", d_q, d_q, small_heads, 1, d_turn[s]);
            pass->wait();
            attend(kinds[s], d_q, from, d_a, small_heads, 1, d_where, true);
            pass->wait();
            mul(p + "attn_output", d_a, d_h, 1);
            pass->wait();
            residual(small_residual, p + "post_attention_norm", p + "ffn_norm", d_h, d_x, 1, small_d, 1);
            pass->wait();
            const uint32_t wide = tensor(p + "ffn_gate").rows();
            mul(p + "ffn_gate", d_h, d_a, 1);
            mul(p + "ffn_up", d_h, d_b, 1);
            pass->wait();
            gate(d_a, {d_b}, wide, d_a, wide, 1);
            pass->wait();
            mul(p + "ffn_down", d_a, d_h, 1);
            pass->wait();
            const string next = i + 1 < small_layers ? "mtp.blk." + to_string(i + 1) + ".attn_norm" : "mtp.output_norm";
            residual(small_residual, p + "post_ffw_norm", next, d_h, d_x, *floats(p + "layer_output_scale"), small_d, 1);
            pass->wait();
        }
        // the scores, and the drafter's own stand-in for the main model's final vector
        mul("mtp.token_embd", d_h, d_logits, 1);
        mul("mtp.nextn.post_projection", d_h, d_in, 1, 0, d);
        pass->wait();
        pass->use(pick_kernel);
        pass->buffer(2, d_logits);
        pass->buffer(3, d_best);
        pass->dispatch(64, 32);
        pass->wait();
        pass->use(pick_best_kernel);
        pass->buffer(2, d_best);
        pass->buffer(3, d_tokens, (j + 1) * 4);
        pass->dispatch(1, 32);
        pass->wait();                                           tell("mtp_scores" + step, d_logits, 1, vocabulary->size());
    }
}

vector<int> Gemma::draft(int last, int drafts) {
    need(small && drafts > 0 && drafts <= max_drafts && seen > 0, "cannot draft that");
    auto * tokens = reinterpret_cast<uint32_t *>(d_tokens.data);
    tokens[0] = last;
    *reinterpret_cast<uint32_t *>(d_where.data) = seen;
    for (int s : {0, 1}) set_turn(small_freq[s], seen, reinterpret_cast<float *>(d_turn[s].data));
    memcpy(d_in.data + d * 4, h.data + size_t(final_row) * d * 4, d * 4);
    spent = 0;
    if (ahead_draft && ahead_drafts == drafts && !note) pass = std::move(ahead_draft);
    else encode_draft(drafts);
    gpu_ms += spent + pass->run();
    pass.reset();
    return {tokens + 1, tokens + 1 + drafts};
}

vector<int> Gemma::next_few(int last, int drafts) {
    // Six guesses cost about 1.3 times as much time as two. That pays off when more than about 65% of them land.
    // The choice is for the round after this one, because its commands are written while this one runs.
    const bool adapt = !drafts;
    if (adapt) drafts = planned;
    planned = !adapt ? drafts : landed > 0.65 * tried ? many_drafts : few_drafts;
    need(drafts < batch, "too many drafts");                    // the sliding cache keeps `batch` spare rows
    const vector<int> guesses = draft(last, drafts);
    vector<int> read = {last};
    read.insert(read.end(), guesses.begin(), guesses.end());
    gpu_ms += forward(read, n_layers, read.size());

    // Row i holds the scores for what follows read[i]. They count while every guess before them was right.
    vector<int> made;
    int right = 0;
    for (;; ++right) {
        made.push_back(pick(scores() + size_t(right) * n_words()));
        if (right == drafts || made.back() != guesses[right]) break;
    }
    seen -= drafts - right;              // forget the wrong guesses; the next pass writes over them
    final_row = right;
    ++rounds;
    guessed += drafts;
    accepted += right;
    landed = 0.97 * landed + right;
    tried = 0.97 * tried + right + (right < drafts);             // guesses after the first wrong one say nothing
    return made;
}

bool Gemma::ends(int token) const { return std::count(end_tokens.begin(), end_tokens.end(), token); }

string Gemma::text(int token) const {
    const string & w = vocabulary->at(token);
    if (w.size() == 6 && w.compare(0, 3, "<0x") == 0) return string(1, char(strtol(w.c_str() + 3, nullptr, 16)));   // one raw byte
    string out;
    for (size_t i = 0; i < w.size();) {                         // the vocabulary writes a space as U+2581
        if (w.compare(i, 3, "\u2581") == 0) { out += ' '; i += 3; }
        else out += w[i++];
    }
    return out;
}

double Gemma::time_layer(int i, int runs, bool only) {
    only_mul = only;
    *reinterpret_cast<uint32_t *>(where.data) = seen;
    pass = std::make_unique<gpu::Pass>(overlap);
    for (int r = 0; r < runs; ++r) layer(i, 1);
    const double ms = pass->run() / runs;
    pass.reset();
    only_mul = false;
    return ms;
}
