// Times Q4_0 matrix x R-vector kernels over every matrix Gemma reads per token.
//   bench MODEL.gguf REPS VARIANT...            GPU time of a whole pass, variants interleaved
//   bench MODEL.gguf check OUTDIR VARIANT...    writes inputs and outputs for the matrices in CHECK
//   bench MODEL.gguf list                       prints the tensor table
// VARIANT:  llama:R            llama.cpp's own choice for R rows
//           llama:R:NT:NSG     its 8x8 tile kernel, NT tiles high, NSG SIMD groups, for every matrix
//           NAME:R:NR0:NSG     kernel NAME from kernels.metal
#include "gguf.h"
#include "gpu.h"
#include "weights.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <tuple>

namespace fs = std::filesystem;
using std::string, std::vector;

static const std::set<string> CHECK = {
    "blk.0.attn_k.weight", "blk.4.attn_q.weight", "blk.0.ffn_down.weight", "blk.15.ffn_gate.weight",
    "blk.15.ffn_down.weight", "blk.0.proj.weight", "per_layer_model_proj.weight"};

static void need(bool ok, const string & what) {
    if (!ok) { fprintf(stderr, "bench: %s\n", what.c_str()); exit(1); }
}

static string read_file(const fs::path & p) {
    std::ifstream f(p, std::ios::binary);
    need(bool(f), "cannot read " + p.string());
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

static void write_file(const fs::path & p, const char * data, size_t n) {
    std::ofstream f(p, std::ios::binary);
    f.write(data, n);
    f.close();
    need(bool(f), "cannot write " + p.string());
}

// llama.cpp's argument layout for its matrix kernels. The tile kernels have no nr0.
struct LlamaArgs {
    int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03;
    int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
    int32_t ne0, ne1;
    union { struct { int32_t nr0; int16_t r2, r3; } row; struct { int16_t r2, r3; } tile; };

    LlamaArgs(const Tensor & t, int R, int nr0) {
        const int32_t cols = t.cols(), rows = t.rows();
        const uint64_t vec = uint64_t(cols) * 4;
        ne00 = cols; ne01 = rows; ne02 = 1; nb00 = 18; nb01 = cols / 32 * 18; nb02 = nb03 = t.bytes;
        ne10 = cols; ne11 = R;    ne12 = 1; nb10 = 4;  nb11 = vec;            nb12 = nb13 = vec * R;
        ne0 = rows; ne1 = R;
        row = {0, 0, 0};
        if (nr0) row = {nr0, 1, 1}; else tile = {1, 1};
    }
};
static_assert(sizeof(LlamaArgs) == 112);

struct Bench {
    fs::path proto;                              // folder with kernels.metal and third_party
    Weights weights;
    vector<Tensor> ops;                          // the matrices of one pass
    gpu::Buffer x, out;
    gpu::Library llama_library;

    Bench(const GGUF & g, fs::path dir) : proto(std::move(dir)), weights(g) {
        for (auto & t : g.tensors) if (t.type == 2 && t.name != "per_layer_token_embd.weight") ops.push_back(t);
        size_t cols = 0, rows = 0;
        for (auto & t : ops) { cols = std::max(cols, t.cols()); rows = std::max(rows, t.rows()); }
        x = gpu::alloc(8 * cols * 4);
        out = gpu::alloc(8 * rows * 4 + 65536);
        srand48(1);
        for (size_t i = 0; i < 8 * cols; ++i) reinterpret_cast<float *>(x.data)[i] = float(drand48() * 2 - 1);
    }
    // the kernels compile from one string, so resolve their few local #includes here
    string inlined(const string & file, std::set<string> & seen) const {
        if (!seen.insert(file).second) return "";
        std::istringstream in(read_file(proto / "third_party/llama.cpp" / file));
        string all, line;
        while (std::getline(in, line)) {
            const auto a = line.find_first_not_of(" \t");
            if (a != string::npos && line.compare(a, 12, "#pragma once") == 0) line.clear();
            else if (a != string::npos && line.compare(a, 10, "#include \"") == 0)
                line = inlined(line.substr(a + 10, line.find('"', a + 10) - a - 10), seen);
            all += line + "\n";
        }
        return all;
    }
    gpu::Library llama() {
        std::set<string> seen;
        if (!llama_library.id) llama_library = gpu::compile(inlined("mul_mv.metal", seen) + inlined("mul_mv_mma.metal", seen));
        return llama_library;
    }
};

struct Variant {
    Bench & b;
    string name;
    int R = 0, threads = 0;                      // Metal lowers `threads` when a kernel needs many registers
    std::function<void(gpu::Pass &, const Tensor &)> encode;
    vector<double> times;

    Variant(Bench & bench, const string & spec) : b(bench), name(spec) {
        vector<string> p;
        std::istringstream in(spec);
        for (string s; std::getline(in, s, ':');) p.push_back(s);
        const bool is_llama = !p.empty() && p[0] == "llama";
        need(p.size() == 4 || (is_llama && p.size() == 2), "bad variant " + spec);
        R = atoi(p[1].c_str());
        const int a = p.size() == 4 ? atoi(p[2].c_str()) : 0, c = p.size() == 4 ? atoi(p[3].c_str()) : 0;
        need(R >= 1 && R <= 8 && (p.size() == 2 || (a > 0 && c > 0)), "bad variant " + spec);
        if (!is_llama) mine(p[0], a, c);
        else if (R == 1 && !a) llama_one_row();
        else llama_tiles(a, c);
    }
    void bind(gpu::Pass & pass, const Tensor & t) const {
        b.weights.bind(pass, 1, t);
        pass.buffer(2, b.x);
        pass.buffer(3, b.out);
    }
    void mine(const string & fn, int nr0, int nsg) {
        const auto k = gpu::kernel(gpu::compile(read_file(b.proto / "kernels.metal"), {{"R", R}, {"NR0", nr0}, {"NSG", nsg}}), fn);
        need(k.max_threads >= 32 * nsg && k.simd_width == 32, name + ": threadgroup too large");
        threads = k.max_threads;
        encode = [=, this](gpu::Pass & pass, const Tensor & t) {
            need(t.rows() % (nr0 * nsg) == 0, t.name + " rows");
            const uint32_t args[] = {uint32_t(t.rows()), uint32_t(t.cols())};
            pass.use(k);
            pass.bytes(0, args, sizeof args);
            bind(pass, t);
            pass.dispatch(t.rows() / (nr0 * nsg), 32 * nsg);
        };
    }
    void llama_one_row() {                       // ggml_metal_op_mul_mat_mv: 4 rows, 2 SIMD groups
        using C = gpu::Constant;
        const auto k = gpu::kernel(b.llama(), "kernel_mul_mv_q4_0_f32",
            {{600, C::Short, 2}, {601, C::Short, 1}, {602, C::Short, 1}, {603, C::Short, 1}, {604, C::Short, 1}, {605, C::Bool, 0}});
        encode = [=, this](gpu::Pass & pass, const Tensor & t) {
            const LlamaArgs args(t, 1, 4);
            pass.use(k);
            pass.bytes(0, &args, sizeof args);
            bind(pass, t);
            pass.scratch(0, 16);
            pass.dispatch((t.rows() + 7) / 8, 32, 2);
        };
    }
    void llama_tiles(int fixed_nt, int fixed_nsg) {        // ggml_metal_op_mul_mat_mma and its tiling rule
        auto cache = std::make_shared<std::map<std::tuple<int, int, int>, gpu::Kernel>>();
        encode = [=, this](gpu::Pass & pass, const Tensor & t) {
            const int rows = t.rows(), cols = t.cols();
            auto halve = [](int n, int limit) { while (n > 1 && n > limit) n /= 2; return n; };
            int nsg = halve(rows <= 64 ? 32 : rows <= 6144 ? 16 : 8, cols / 32);
            int nt = halve(4, std::min(16384 / (nsg * 256), rows / 1024));
            if (fixed_nt) { nsg = std::min(fixed_nsg, cols / 32); nt = fixed_nt; }
            auto kernel = [&](int nsg) {
                auto & k = (*cache)[{nt, nsg, cols}];
                using C = gpu::Constant;
                if (!k.id) k = gpu::kernel(b.llama(), "kernel_mul_mv_mma_q4_0_f32_nt" + std::to_string(nt) + "_rt1",
                    {{2300, C::Short, nsg}, {2301, C::Short, 1}, {2302, C::Short, 1}, {2303, C::Short, 1}, {2304, C::Int, cols}, {2305, C::Bool, 0}});
                return k;
            };
            while (nsg > 1 && kernel(nsg).max_threads < nsg * 32) nsg /= 2;
            const LlamaArgs args(t, R, 0);
            pass.use(kernel(nsg));
            pass.bytes(0, &args, sizeof args);
            bind(pass, t);
            pass.buffer(4, b.out);
            pass.scratch(0, nsg * nt * 256);
            pass.dispatch((rows + 8 * nt - 1) / (8 * nt), 32, nsg);
        };
    }
    double run(const vector<Tensor> & ops) const {
        gpu::Pass pass;
        for (auto & t : ops) encode(pass, t);
        return pass.run();
    }
};

int main(int argc, char ** argv) {
    need(argc >= 3, "usage: bench MODEL.gguf REPS|check OUTDIR|list VARIANT...");
    const GGUF g(argv[1]);
    const string mode = argv[2];
    if (mode == "list") {
        for (auto & t : g.tensors) {
            printf("%s %u %zu %zu", t.name.c_str(), t.type, t.offset, t.bytes);
            for (auto n : t.shape) printf(" %llu", n);
            printf("\n");
        }
        return 0;
    }
    Bench bench(g, fs::canonical(argv[0]).parent_path().parent_path() / "metal-proto");
    const bool check = mode == "check";
    need(argc >= (check ? 5 : 4), "no variants given");
    const int reps = check ? 0 : atoi(argv[2]);
    need(check || reps > 0, "REPS must be a positive number");
    vector<Variant> variants;
    variants.reserve(argc);                      // the encode functions point at their variant, so it must not move
    for (int i = check ? 4 : 3; i < argc; ++i) variants.emplace_back(bench, argv[i]);
    if (check) {
        const fs::path dir = argv[3];
        write_file(dir / "x.bin", bench.x.data, bench.x.size);
        for (auto & v : variants)
            for (auto & t : bench.ops) if (CHECK.count(t.name)) {
                v.run({t});
                write_file(dir / (v.name + "|" + t.name + ".bin"), bench.out.data, v.R * t.rows() * 4);
            }
        return 0;
    }
    size_t bytes = 0;
    for (auto & t : bench.ops) bytes += t.bytes;
    for (auto & v : variants) v.run(bench.ops);    // warm-up: page in the file, compile kernels
    for (int i = 0; i < reps; ++i) for (auto & v : variants) v.times.push_back(v.run(bench.ops));
    printf("variant             best ms  median ms   GB/s  max threads\n");
    for (auto & v : variants) {
        std::sort(v.times.begin(), v.times.end());
        const double median = v.times[v.times.size() / 2];
        printf("%-18s%8.1f %10.1f %6.1f", v.name.c_str(), v.times[0], median, bytes / median / 1e6);
        if (v.threads) printf(" %8d", v.threads);
        printf("\n");
    }
}
