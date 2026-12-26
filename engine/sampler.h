// Picks a token at random, in proportion to how likely the model finds it.
// First it drops all but the `top_k` likeliest tokens, then the unlikely tail: it keeps the fewest
// tokens that together hold `top_p` of the probability. Without that, the thousands of tokens that are
// each nearly impossible would together come up now and then, and derail the text.
#pragma once
#include <algorithm>
#include <arm_neon.h>
#include <cmath>
#include <cstdint>
#include <random>
#include <utility>
#include <vector>

struct Sampler {
    int top_k = 64;
    float top_p = 0.95f, temperature = 1;        // temperature: below 1 favours the likeliest tokens, above 1 evens them out
    float softcap = 0;                           // the model squashes its scores with softcap * tanh(score / softcap)
    std::mt19937_64 random;

    // `scores`: n of them, a multiple of 64
    int operator()(const float * scores, size_t n) {
        // the top_k best scores, as a heap with the worst on top
        using Entry = std::pair<float, int>;
        std::vector<Entry> & best = kept;
        best.clear();
        const auto better = [](const Entry & a, const Entry & b) { return a.first > b.first || (a.first == b.first && a.second < b.second); };
        for (size_t i = 0; i < n; i += 64) {
            if (int(best.size()) == top_k) {     // skip 64 at once if none is good enough; nearly always so
                float32x4_t m = vld1q_f32(scores + i);
                for (int j = 4; j < 64; j += 4) m = vmaxq_f32(m, vld1q_f32(scores + i + j));
                if (vmaxvq_f32(m) <= best.front().first) continue;
            }
            for (size_t j = i; j < i + 64; ++j) {
                if (int(best.size()) == top_k) {
                    if (scores[j] <= best.front().first) continue;
                    std::pop_heap(best.begin(), best.end(), better);
                    best.pop_back();
                }
                best.push_back({scores[j], int(j)});
                std::push_heap(best.begin(), best.end(), better);
            }
        }
        std::sort(best.begin(), best.end(), better);

        if (softcap) for (auto & b : best) b.first = softcap * std::tanh(b.first / softcap);
        weigh(1);
        double sum = 0;
        size_t count = 0;
        while (count < best.size() && sum < top_p) sum += weights[count++];
        best.resize(count);
        weigh(temperature);
        // exactly one random number per token, so that a seed gives the same text however the scores were made
        double r = std::uniform_real_distribution<double>(0, 1)(random);
        for (size_t i = 0; i < count; ++i) if ((r -= weights[i]) < 0) return best[i].second;
        return best[count - 1].second;
    }

private:
    void weigh(float t) {                        // scores to probabilities that add up to 1
        weights.clear();
        double sum = 0;
        for (auto & b : kept) { weights.push_back(std::exp(double(b.first - kept[0].first) / t)); sum += weights.back(); }
        for (auto & w : weights) w /= sum;
    }
    std::vector<std::pair<float, int>> kept;
    std::vector<double> weights;
};
