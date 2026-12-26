// Saves llama.cpp's intermediate results for a prompt, as the reference for our own forward pass.
//   dump_reference MODEL.gguf OUTDIR TOKEN_ID...
//   DUMP_ONLY=l_out      save only names starting with this
//   DUMP_BATCH=8         feed the prompt in pieces of 8 tokens and join the results (with DUMP_ONLY).
//                        Use it for long prompts: bigger pieces go through 16-bit multiplies, error about 1e-3
// Runs on the GPU with a 32-bit KV cache: llama.cpp's CPU path rounds activations to 8 bits.
#include "ggml-backend.h"
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static std::string outdir;
static const char * only = getenv("DUMP_ONLY");
static const int batch = getenv("DUMP_BATCH") ? atoi(getenv("DUMP_BATCH")) : 1024;

static bool save(ggml_tensor * t, bool ask, void *) {
    const std::string name = t->name;
    if (name.find(' ') != std::string::npos || name.find('/') != std::string::npos) return !ask;   // views and copies
    if (only && name.rfind(only, 0) != 0) return !ask;
    if (ask) return t->type == GGML_TYPE_F32;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    std::vector<char> data(ggml_nbytes(t));
    ggml_backend_tensor_get(t, data.data(), 0, data.size());
    // four int64 dims (ggml order), then the data; a repeated name keeps the last result
    const std::string path = outdir + "/" + name + ".bin";
    FILE * f = batch < 1024 ? fopen(path.c_str(), "r+b") : nullptr;
    if (f) {                                               // a later piece: add its rows to the count, append its data
        int64_t ne[4];
        fread(ne, sizeof(int64_t), 4, f);
        ne[1] += t->ne[1];
        rewind(f); fwrite(ne, sizeof(int64_t), 4, f); fseek(f, 0, SEEK_END);
    } else {
        f = fopen(path.c_str(), "wb");
        fwrite(t->ne, sizeof(int64_t), 4, f);
    }
    fwrite(data.data(), 1, data.size(), f);
    fclose(f);
    return true;
}

int main(int argc, char ** argv) {
    if (argc < 4) return fprintf(stderr, "usage: dump_reference MODEL.gguf OUTDIR TOKEN_ID...\n"), 1;
    outdir = argv[2];
    std::vector<llama_token> tokens;
    for (int i = 3; i < argc; ++i) tokens.push_back(atoi(argv[i]));

    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = 1024; cp.n_batch = 1024; cp.n_ubatch = batch;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.cb_eval = save;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;

    llama_batch b = llama_batch_init(tokens.size(), 0, 1);
    b.n_tokens = tokens.size();
    for (int i = 0; i < b.n_tokens; ++i) {                 // ask for every token's output, so no rows are dropped
        b.token[i] = tokens[i]; b.pos[i] = i; b.n_seq_id[i] = 1; b.seq_id[i][0] = 0; b.logits[i] = true;
    }
    const int err = llama_decode(ctx, b);
    llama_free(ctx); llama_model_free(model);
    return err;
}
