//   gemma MODEL.gguf chat [web] [maths]                       a conversation; `web`: in the browser; `maths`: with thinking
//                                                            SEED=n makes its random choices repeatable, GREEDY=1 always takes the likeliest
//                                                            HOLD=n keeps the model in memory for n seconds after an answer (180)
//   gemma MODEL.gguf pick COUNT TOKEN_ID...                   COUNT random choices for the one token that follows
//   gemma MODEL.gguf dump OUTDIR LAYERS BATCH TOKEN_ID...    saves intermediate results for ../test_gemma.py
//                                                            DUMP_ONLY=l_out saves only names starting with this
//   gemma MODEL.gguf say COUNT TOKEN_ID...                    continues the prompt by up to COUNT tokens, always the likeliest
//   gemma MODEL.gguf ids COUNT TOKEN_ID...                    the same, printed as token numbers
//   gemma MODEL.gguf speed COUNT                              tok/s for COUNT tokens after a one-token prompt
//   gemma MODEL.gguf encode plain|special                    token numbers for the text on standard input
//   gemma MODEL.gguf time LAYER                              time for one token with a full window
#include "chat.h"
#include "server.h"
#include "gemma.h"
#include "sampler.h"
#include "tokenizer.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>

namespace fs = std::filesystem;
using std::string, std::vector;

static int usage() {
    fprintf(stderr, "usage: gemma MODEL.gguf chat [web] [maths] | say|ids|pick COUNT TOKEN_ID... | speed COUNT | time LAYER | dump OUTDIR LAYERS BATCH TOKEN_ID...\n");
    return 1;
}

int main(int argc, char ** argv) {
    if (argc < 3 || (argc < 4 && string(argv[2]) != "chat")) return usage();
    const string mode = argv[2], kernels = fs::canonical(argv[0]).parent_path() / "kernels.metal";

    if (mode == "encode") {
        const GGUF file(argv[1]);
        const string text((std::istreambuf_iterator<char>(std::cin)), {});
        for (int t : Tokenizer(file).encode(text, string(argv[3]) == "special")) printf("%d\n", t);
        return 0;
    }

    // KV32=1 keeps the cache in 32-bit floats: slower, for telling a bug from rounding
    const bool kv16 = !getenv("KV32");
    // SERIAL=1 runs one kernel at a time; SCORES=file saves every score, to compare the two (check_overlap.sh)
    const bool serial = getenv("SERIAL");
    // DRAFTS=n guesses n tokens ahead with the drafter, DRAFTS=auto as many as pay off; it is in the same folder as the model
    const bool adapt = getenv("DRAFTS") && string(getenv("DRAFTS")) == "auto";
    const int drafts = adapt ? Gemma::many_drafts : getenv("DRAFTS") ? atoi(getenv("DRAFTS")) : 0;
    const string drafter = drafts ? (fs::path(argv[1]).parent_path() / "mtp-gemma-4-E2B-it.gguf").string() : "";
    if (drafts < 0 || drafts > Gemma::max_drafts) { fprintf(stderr, "DRAFTS must be 0 to %d\n", Gemma::max_drafts); return 1; }
    const int batch = getenv("BATCH") ? atoi(getenv("BATCH")) : 128;          // most prompt tokens in one pass
    auto sampler = [](const Gemma & model) {
        Sampler s;
        s.softcap = model.softcap;
        s.random.seed(getenv("SEED") ? atoll(getenv("SEED")) : std::random_device()());
        return s;
    };
    if (mode == "chat") {
        bool maths = false, web = false;
        for (int i = 3; i < argc; ++i) {
            const string word = argv[i];
            if (word == "maths") maths = true; else if (word == "web") web = true; else return usage();
        }
        const int context = 8192;
        const string small = fs::path(argv[1]).parent_path() / "mtp-gemma-4-E2B-it.gguf";
        Gemma model(argv[1], kernels, context, batch, kv16, small, true);
        if (!getenv("GREEDY")) model.choose = sampler(model);
        const Tokenizer tokenizer(model.file());
        const double hold = getenv("HOLD") ? atof(getenv("HOLD")) : 180;
        if (web) return serve(model, tokenizer, context, maths, hold, fs::path(kernels).parent_path() / "web", getenv("PORT") ? atoi(getenv("PORT")) : 9932);
        return chat(model, tokenizer, context, maths, hold);
    }
    if (mode == "pick" && argc >= 5) {
        vector<int> tokens;
        for (int i = 4; i < argc; ++i) tokens.push_back(atoi(argv[i]));
        Gemma model(argv[1], kernels, std::max<int>(1024, tokens.size()), batch, kv16);
        model.next(tokens);
        Sampler s = sampler(model);
        for (int i = 0; i < atoi(argv[3]); ++i) printf("%d\n", s(model.scores(), model.n_words()));
        return 0;
    }
    using clock = std::chrono::steady_clock;
    auto since = [](clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); };

    if ((mode == "say" || mode == "ids") && argc >= 5) {
        const int count = atoi(argv[3]);
        vector<int> tokens;
        for (int i = 4; i < argc; ++i) tokens.push_back(atoi(argv[i]));
        Gemma model(argv[1], kernels, std::max<int>(8192, tokens.size() + 1), batch, kv16, drafter);
        model.overlap = !serial;
        if (getenv("SEED")) model.choose = sampler(model);           // SEED=n picks at random, repeatably
        std::ofstream scores;
        if (const char * f = getenv("SCORES")) scores.open(f, std::ios::binary);
        const size_t prompt = tokens.size();
        double first = 0, rest = 0;
        int made = 0;
        bool done = false;
        while (!done && made < count && model.seen + drafts < 8192) {
            const auto t = clock::now();
            const vector<int> fresh = made && drafts ? model.next_few(tokens[0], adapt ? 0 : drafts) : vector<int>{model.next(tokens)};
            (made ? rest : first) += since(t);
            if (scores.is_open()) scores.write(reinterpret_cast<const char *>(model.scores()), model.n_words() * 4);
            for (int token : fresh) {
                if ((done = model.ends(token) || made == count)) break;
                if (mode == "say") printf("%s", model.text(token).c_str()); else printf("%d ", token);
                ++made;
            }
            fflush(stdout);
            tokens = {fresh.back()};
        }
        printf("\n");
        fprintf(stderr, "prompt: %zu tokens in %.0f ms; then %.1f tok/s", prompt, first, made > 1 ? 1000 * (made - 1) / rest : 0);
        if (model.rounds) fprintf(stderr, "; %d of %d drafts accepted, %.1f ms a round", model.accepted, model.guessed, rest / model.rounds);
        fprintf(stderr, "\n");
        return 0;
    }
    if (mode == "speed") {
        const int count = atoi(argv[3]);
        if (count < 1) return usage();
        Gemma model(argv[1], kernels, std::max(1024, count + 8), 3, kv16);
        int token = model.next({2, 818, 5279});                 // warm-up: brings the weights into memory
        const double before = model.gpu_ms;
        const auto t = clock::now();
        for (int i = 0; i < count; ++i) token = model.next({token});
        const double wall = since(t) / count, gpu = (model.gpu_ms - before) / count;
        printf("%d tokens: %.1f tok/s, %.2f ms each: %.2f on the GPU, %.2f around it\n", count, 1000 / wall, wall, gpu, wall - gpu);
        return 0;
    }
    if (mode == "dump" && argc >= 7) {
        const int layers = atoi(argv[4]), batch = atoi(argv[5]);
        if (batch < 1) return usage();
        vector<int> tokens;
        for (int i = 6; i < argc; ++i) tokens.push_back(atoi(argv[i]));
        Gemma model(argv[1], kernels, std::max<int>(1024, tokens.size()), batch, kv16, drafter);

        struct Result { int64_t dims[4]; vector<float> data; };
        std::map<string, Result> results;
        vector<float> none;
        const char * only = getenv("DUMP_ONLY");
        model.note = [&](const string & name, const float * data, size_t n, size_t width) {
            if (only && name.rfind(only, 0) != 0) return;
            auto & r = results[name];
            r.dims[0] = width; r.dims[1] += n; r.dims[2] = r.dims[3] = 1;
            r.data.insert(r.data.end(), data, data + n * width);
        };
        for (size_t i = 0; i < tokens.size(); i += batch) {
            const vector<int> part(tokens.begin() + i, tokens.begin() + std::min(i + batch, tokens.size()));
            model.forward(part, layers, layers == model.n_layers && batch <= 8 ? part.size() : 0);     // room to score 8 tokens
        }
        if (drafts) for (int t : model.draft(atoi(getenv("LAST")), drafts)) printf("%d ", t);      // guesses after token LAST
        for (float & v : results.count("result_output") ? results["result_output"].data : none) v = model.squash(v);
        for (auto & [name, r] : results) {
            std::ofstream f(fs::path(argv[3]) / (name + ".bin"), std::ios::binary);
            f.write(reinterpret_cast<char *>(r.dims), sizeof r.dims);
            f.write(reinterpret_cast<char *>(r.data.data()), r.data.size() * 4);
            f.close();
            if (!f) { fprintf(stderr, "cannot write %s\n", name.c_str()); return 1; }
        }
        return 0;
    }
    if (mode == "time") {
        const int layer = atoi(argv[3]);
        Gemma model(argv[1], kernels, 1024, 3, kv16);
        if (layer < 0 || layer >= model.n_layers) return usage();
        for (int i = 0; i < 200; ++i) model.forward({818, 5279, 529}, layer < model.n_own_kv ? layer + 1 : model.n_own_kv);
        vector<double> all, mul;
        for (int i = 0; i < 40; ++i) {
            all.push_back(model.time_layer(layer, 40, false));
            mul.push_back(model.time_layer(layer, 40, true));
        }
        auto median = [](vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        printf("layer %d, 1 token, %d in the cache: %.3f ms; the multiplies alone %.3f ms\n", layer, model.seen, median(all), median(mul));
        return 0;
    }
    return usage();
}
