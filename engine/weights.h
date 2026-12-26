// GPU buffers over the mapped model file, without copying.
#pragma once
#include "gguf.h"
#include "gpu.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

struct Weights {
    struct Range { size_t lo, hi; gpu::Buffer buffer; };
    std::vector<Range> ranges;

    // Everything except the per-layer table. It is 1.3 GB and we need one row per token, so the CPU
    // reads that row and the buffers split around the table: the GPU never holds it in memory.
    explicit Weights(const GGUF & g) {
        std::vector<Tensor> all;
        for (auto & t : g.tensors) if (t.name != "per_layer_token_embd.weight") all.push_back(t);
        std::sort(all.begin(), all.end(), [](auto & a, auto & b) { return a.offset < b.offset; });
        const size_t page = getpagesize();
        for (auto & t : all) {
            if (!ranges.empty() && t.offset - ranges.back().hi < 100'000'000) ranges.back().hi = t.offset + t.bytes;
            else ranges.push_back({t.offset / page * page, t.offset + t.bytes, {}});
        }
        for (auto & r : ranges) r.buffer = gpu::wrap(g.data + r.lo, (r.hi - r.lo + page - 1) / page * page);
    }
    void bind(gpu::Pass & pass, int index, const Tensor & t) const {
        for (auto & r : ranges)
            if (r.lo <= t.offset && t.offset + t.bytes <= r.hi) return pass.buffer(index, r.buffer, t.offset - r.lo);
        fprintf(stderr, "weights: no buffer for %s\n", t.name.c_str());
        exit(1);
    }
};
