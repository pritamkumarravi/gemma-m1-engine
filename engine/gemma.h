// Gemma 4 E2B on the GPU. Mirrors ../gemma.py step by step.
#pragma once
#include "gguf.h"
#include "gpu.h"
#include "weights.h"
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

struct Place { uint32_t first = 0, slots = UINT32_MAX; };         // row i is at (first + i) % slots

class Gemma {
public:
    // Receives each intermediate result, for checking. When set, the GPU stops after every step.
    using Note = std::function<void(const std::string & name, const float * data, size_t tokens, size_t width)>;

    Gemma(const std::string & model, const std::string & kernels, int context, int batch, bool kv16 = true,
          const std::string & drafter = "", bool keep_all = false);
    // `keep_all`: sliding layers keep every token too, not only their window, so that `rewind` can go anywhere

    // Run `tokens` (at most `batch`) through the first `layers` layers. Returns GPU milliseconds.
    // They continue the tokens already in the cache.
    // With all layers, `score_rows` of the last tokens are also scored against the vocabulary.
    double forward(const std::vector<int> & tokens, int layers, int score_rows = 0);

    // Forget all but the first `to` tokens.
    void rewind(int to);

    // How to pick a token from its scores (before squash). The likeliest, unless this is set.
    std::function<int(const float * scores, size_t n)> choose;

    // Read `tokens` and return the next one.
    int next(const std::vector<int> & tokens);

    // The same text, several tokens at a time. `last` is the newest token, not yet read. The small drafter
    // guesses the next `drafts` tokens; the main model then reads them all in one pass and keeps the ones
    // it would have picked itself, plus one of its own. Follows a call of `next` or of itself.
    // Without `drafts` it adapts: `many_drafts` while the guesses land, as in maths and code, else `few_drafts`.
    std::vector<int> next_few(int last, int drafts = 0);
    static constexpr int few_drafts = 2, many_drafts = 6;

    // The drafter's guesses for what follows `last`.
    std::vector<int> draft(int last, int drafts);
    static constexpr int max_drafts = 7;
    static constexpr int few = max_drafts + 1, chunks = 7;       // tokens per writing pass; CHUNKS in kernels.metal

    // The scores behind the last `next`, one per vocabulary entry, before squash().
    const float * scores() const { return reinterpret_cast<const float *>(logits.data); }
    size_t n_words() const { return vocabulary->size(); }

    std::string text(int token) const;
    float softcap;
    float squash(float score) const;     // the model's final scores
    const GGUF & file() const { return main.file; }
    bool ends(int token) const;          // is this an end-of-answer token?

    // GPU milliseconds for one token in one layer, averaged over many runs in a single pass, because
    // the GPU does not reach full speed in a pass this short. The result itself is meaningless.
    double time_layer(int layer, int runs, bool only_mul);

    int n_layers, n_own_kv;
    bool overlap = true;                 // let independent kernels run at the same time
    double gpu_ms = 0;                   // total so far, from `next`
    int rounds = 0, guessed = 0, accepted = 0;                   // from `next_few`
    int seen = 0;                        // tokens in the cache, which is also the next position
    Note note;

private:
    struct At { gpu::Buffer buffer; size_t floats = 0; };         // a place inside a buffer
    struct Kind {                        // sliding or global layers
        int head, window, slots;
        std::vector<double> freq;        // RoPE: how far each pair turns per position
        gpu::Kernel norm_turn, norm_turn_store, attend_many, attend_split, attend_join;
        gpu::Buffer turn;                // cosines and sines for the current tokens
    };

    struct Source {                      // a model file: the main model or the drafter
        GGUF file;
        Weights weights;
        explicit Source(const std::string & path) : file(path), weights(file) {}
    };
    struct Found { const Tensor * tensor; const Source * source; };

    const Found & find(const std::string & name) const;           // the drafter's names start with "mtp."
    const Tensor & tensor(const std::string & name) const { return *find(name).tensor; }
    const float * floats(const std::string & name) const;         // an F32 tensor, on the CPU
    std::vector<double> frequencies(const Source & s, const std::string & prefix, bool sliding, int head) const;
    void set_turn(const std::vector<double> & freq, int at, float * row) const;
    void open_drafter(const std::string & path, const std::string & source);
    void encode_draft(int drafts);
    int pick(const float * scores) const;
    void bind(int index, const Found & f);
    void attend(const Kind & k, const gpu::Buffer & q, int from, const gpu::Buffer & out, uint32_t heads, int n,
                const gpu::Buffer & at, bool skip_self);
    void prepare(const std::vector<int> & tokens);                // CPU part: table look-ups and RoPE angles
    void per_layer_inputs(int n);
    std::string gain_after(int i) const; // the norm that follows layer i
    void layer(int i, int n);          // expects x, and its norm in h; leaves the same for the next layer
    void score(int n, int rows);
    void read(const std::vector<int> & tokens);
    void encode_last(int n);
    void encode(int n, int layers, int score_rows);               // write the GPU commands for a pass
    void tell(const std::string & name, const gpu::Buffer & b, size_t tokens, size_t width, Place from = {}, bool half = false);

    bool start(const gpu::Kernel & k);
    void bind_gain(int index, const std::string & name, size_t width);
    void mul(const std::string & name, const gpu::Buffer & in, const gpu::Buffer & out, int n, size_t in_row = 0,
             size_t out_floats = 0);
    void norm(const std::string & gain, const gpu::Buffer & in, const gpu::Buffer & out, size_t vectors, uint32_t width,
              float eps_scale = 1);
    void norm_store(const gpu::Buffer & in, const gpu::Buffer & cache, size_t vectors, uint32_t width, Place to);
    void norm_turn(const Kind & k, const std::string & gain, const gpu::Buffer & in, const gpu::Buffer & out, uint32_t heads,
                   int n, const gpu::Buffer & turn, Place to = {});
    void residual(const gpu::Kernel & k, const std::string & gain, const std::string & next_gain, const gpu::Buffer & h,
                  const gpu::Buffer & x, float scale, uint32_t width, int n);
    void gate(const gpu::Buffer & a, At b, uint32_t b_stride, const gpu::Buffer & out, uint32_t width, int n);
    void add(const gpu::Buffer & a, const gpu::Buffer & b, const gpu::Buffer & out, float scale, uint32_t width, int n);

    Source main;
    std::unique_ptr<Source> small;       // the drafter, if there is one
    std::unordered_map<std::string, Found> by_name;
    int d, ple, heads, batch;
    float eps;
    std::vector<int> end_tokens;
    const std::vector<std::string> * vocabulary;
    std::vector<bool> sliding;
    Kind kinds[2];                       // [0] global, [1] sliding
    std::vector<gpu::Buffer> keys, values;                        // one pair per layer 0-14
    gpu::Kernel mul_kernels[4], mul_tiles, mul_many, norm_kernel, norm_store_kernel, residual_kernel, gate_kernel, add_kernel, copy_kernel;
    gpu::Buffer ones, x, h, a, b, q, k, v, per_layer, logits;             // work space; x carries the tokens from layer to layer
    struct { gpu::Buffer x, per_layer, where, turn[2]; } other;   // a second set of inputs, for `read`
    bool reading = false;                // this pass is for a prompt: only the caches matter
    bool alone = false;                  // these layers are for the prompt's last token only, moved to row 0
    gpu::Buffer last_where, last_turn[2];                         // its position and RoPE turns
    gpu::Buffer attend_parts, attend_tops;                        // what each threadgroup of attend_split found
    std::unique_ptr<gpu::Pass> pass;     // the one being written
    std::unique_ptr<gpu::Pass> ahead, ahead_draft;                // written early, while the GPU was busy
    int ahead_rows = 0, ahead_drafts = 0;                         // and what they are for
    int planned = few_drafts;                                     // guesses in the next round
    double landed = 0, tried = 0;                                 // recent guesses; older ones count less and less
    int position = 0;                    // of the first token in the pass
    int final_row = 0;                   // the row of h with the final vector of the newest token read
    gpu::Buffer zero, where;             // positions for the kernels: always 0, and `position`

    // the drafter: d_in is its input (an embedding, then a final vector), the rest is work space
    int small_d = 0, small_heads = 0, small_layers = 0;
    std::vector<bool> small_sliding;
    std::vector<double> small_freq[2];
    gpu::Kernel small_residual, lookup_kernel, pick_kernel, pick_best_kernel;
    gpu::Buffer d_in, d_x, d_h, d_a, d_b, d_q, d_logits, d_best, d_tokens, d_where, d_turn[2];
    double spent = 0;
    bool only_mul = false, kv16;         // kv16: the cache holds 16-bit floats, not 32-bit
};
