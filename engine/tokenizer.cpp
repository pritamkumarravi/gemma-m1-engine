#include "tokenizer.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <queue>

using std::string, std::string_view, std::vector;

static const vector<string> & strings(const GGUF & f, const string & key) {
    const auto it = f.meta.find(key);
    if (it == f.meta.end() || !std::holds_alternative<vector<string>>(it->second)) {
        fprintf(stderr, "the model has no %s\n", key.c_str());
        exit(1);
    }
    return std::get<vector<string>>(it->second);
}

Tokenizer::Tokenizer(const GGUF & file) {
    const auto & tokens = strings(file, "tokenizer.ggml.tokens"), & merges = strings(file, "tokenizer.ggml.merges");
    const auto types = file.meta.find("tokenizer.ggml.token_type");
    if (types == file.meta.end() || !std::holds_alternative<vector<double>>(types->second)) { fprintf(stderr, "the model has no token types\n"); exit(1); }
    ids.reserve(tokens.size());
    ranks.reserve(merges.size());
    for (size_t i = 0; i < tokens.size(); ++i) {
        ids.emplace(tokens[i], i);
        const int type = std::get<vector<double>>(types->second).at(i);
        if (type == 3 || type == 4) specials.push_back(tokens[i]);
    }
    for (size_t i = 0; i < merges.size(); ++i) ranks.emplace(merges[i], i);
    std::stable_sort(specials.begin(), specials.end(), [](auto a, auto b) { return a.size() > b.size(); });
}

int Tokenizer::id(const string & token) const {
    const auto it = ids.find(token);
    if (it == ids.end()) { fprintf(stderr, "the model has no token %s\n", token.c_str()); exit(1); }
    return it->second;
}

// Byte-pair encoding: start from single characters, then keep joining the neighbouring pair that comes
// first in the model's list of merges, until no neighbours are in the list.
void Tokenizer::encode_line(const string & line, vector<int> & out) const {
    if (line[0] == '\n') {                       // a run of newlines is one token, if there is one that long
        if (const auto it = ids.find(line); it != ids.end()) { out.push_back(it->second); return; }
    }
    struct Piece { size_t at, size; int before, after; };         // a linked list, so that joining is cheap
    vector<Piece> pieces;
    for (size_t i = 0; i < line.size();) {
        const unsigned char c = line[i];
        const size_t size = std::min<size_t>(c < 0xC0 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4, line.size() - i);
        pieces.push_back({i, size, int(pieces.size()) - 1, int(pieces.size()) + 1});
        i += size;
    }
    pieces.back().after = -1;

    struct Pair { int rank, left, right; size_t size; };
    auto later = [](const Pair & a, const Pair & b) { return a.rank != b.rank ? a.rank > b.rank : a.left > b.left; };
    std::priority_queue<Pair, vector<Pair>, decltype(later)> queue(later);
    string key;
    auto offer = [&](int left, int right) {
        if (left < 0 || right < 0) return;
        const auto & a = pieces[left], & b = pieces[right];
        key.assign(line, a.at, a.size).append(1, ' ').append(line, b.at, b.size);
        if (const auto it = ranks.find(key); it != ranks.end()) queue.push({it->second, left, right, a.size + b.size});
    };
    for (int i = 1; i < int(pieces.size()); ++i) offer(i - 1, i);
    while (!queue.empty()) {
        const Pair p = queue.top();
        queue.pop();
        auto & a = pieces[p.left], & b = pieces[p.right];
        if (!a.size || !b.size || a.size + b.size != p.size) continue;      // one of them has been joined since
        a.size += b.size;
        b.size = 0;
        a.after = b.after;
        if (a.after >= 0) pieces[a.after].before = p.left;
        offer(a.before, p.left);
        offer(p.left, a.after);
    }
    for (const auto & p : pieces) {
        if (!p.size) continue;
        if (const auto it = ids.find(string_view(line).substr(p.at, p.size)); it != ids.end()) { out.push_back(it->second); continue; }
        for (size_t i = p.at; i < p.at + p.size; ++i) {           // not in the vocabulary: spell out its bytes
            char byte[8];
            snprintf(byte, sizeof byte, "<0x%02X>", (unsigned char) line[i]);
            out.push_back(id(byte));
        }
    }
}

vector<int> Tokenizer::encode(const string & text, bool special) const {
    vector<int> out;
    string line;
    auto flush = [&] { if (!line.empty()) encode_line(line, out); line.clear(); };
    for (size_t i = 0; i < text.size();) {
        if (special && text[i] == '<') {
            const auto it = std::find_if(specials.begin(), specials.end(), [&](auto s) { return text.compare(i, s.size(), s) == 0; });
            if (it != specials.end()) {
                flush();
                out.push_back(ids.at(*it));
                i += it->size();
                continue;
            }
        }
        // text and runs of newlines are encoded separately
        if (!line.empty() && (line.back() == '\n') != (text[i] == '\n')) flush();
        if (text[i] == ' ') line += "\u2581"; else line += text[i];         // the vocabulary writes a space as U+2581
        ++i;
    }
    flush();
    return out;
}
