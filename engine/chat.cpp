// The chat loop. The model has no memory of its own: each time, it must have the whole conversation in
// its cache. So we keep the conversation as a list of tokens, and before each answer read only the part
// that is not in the cache yet.
#include "chat.h"
#include <chrono>
#include <csignal>
#include <cstdio>
#include <editline/readline.h>
#include <fstream>
#include <iostream>
#include <unistd.h>

using std::string, std::vector;

static volatile sig_atomic_t stop = 0;

static bool read_line(const char * prompt, string & line) {
    if (!isatty(STDIN_FILENO)) return bool(std::getline(std::cin, line));
    char * typed = readline(prompt);             // the terminal's own input stops at 1024 characters a line
    if (!typed) return false;
    line = typed;
    if (*typed) add_history(typed);
    free(typed);
    return true;
}

static string trim(const string & s) {
    const char * space = " \t\r\n";
    const size_t a = s.find_first_not_of(space);
    return a == string::npos ? "" : s.substr(a, s.find_last_not_of(space) - a + 1);
}

// One question or several lines between """ and """. False at the end of the input.
static bool read_question(string & text) {
    if (!read_line("\n> ", text)) return false;
    text = trim(text);
    if (text.rfind("\"\"\"", 0) != 0) return true;
    text.erase(0, 3);
    for (string line; text.find("\"\"\"") == string::npos;) {
        if (!read_line(". ", line)) break;
        text += "\n" + line;
    }
    text = trim(text.substr(0, text.find("\"\"\"")));
    return true;
}

size_t whole_characters(const string & s) {
    for (size_t back = 1; back <= 3 && back <= s.size(); ++back) {
        const unsigned char c = s[s.size() - back];
        if (c < 0x80) break;
        if (c >= 0xC0) {                         // the start of a character of `need` bytes
            const size_t need = c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            if (need > back) return s.size() - back;
            break;
        }
    }
    return s.size();
}

// Prints text as it comes. A character can be spread over several tokens, so incomplete ones wait.
struct Printer {
    bool colour = isatty(STDOUT_FILENO), dim = false, started = false;
    string waiting;
    void style(bool d) {
        if (d == dim) return;
        if (colour) printf(d ? "\033[2m" : "\033[0m");
        dim = d;
    }
    void add(const string & s) {
        waiting += s;
        if (!started) waiting.erase(0, waiting.find_first_not_of(" \n"));   // no blank lines before the text
        const size_t whole = whole_characters(waiting);
        started |= whole > 0;
        fwrite(waiting.data(), 1, whole, stdout);
        waiting.erase(0, whole);
        fflush(stdout);
    }
    void end() { fwrite(waiting.data(), 1, waiting.size(), stdout); waiting.clear(); style(false); started = false; }
};

int chat(Gemma & model, const Tokenizer & tokenizer, int context, bool maths, double hold) {
    using clock = std::chrono::steady_clock;
    const int turn = tokenizer.id("<|turn>"), turn_end = tokenizer.id("<turn|>"), channel = tokenizer.id("<|channel>"),
              channel_end = tokenizer.id("<channel|>"), tool = tokenizer.id("<|tool_response>");
    const int reserve = 1024;                    // room to keep free for an answer
    const bool person = isatty(STDIN_FILENO);
    const char * log = getenv("CHAT_LOG");       // for check_chat.py: the tokens the model saw, one line per answer

    vector<int> cached;                          // what the model has read
    vector<vector<int>> turns;                   // finished questions and answers, in Gemma's format
    auto start = [&] {
        vector<int> t = {tokenizer.id("<bos>")};
        if (maths) for (int x : tokenizer.encode("<|turn>system\n<|think|>\n<turn|>\n", true)) t.push_back(x);
        return t;
    };
    auto append = [](vector<int> & to, const vector<int> & from) { to.insert(to.end(), from.begin(), from.end()); };
    struct sigaction act = {}, normal;
    act.sa_handler = [](int) { stop = 1; };

    if (person) printf("Gemma 4 E2B%s. /new starts over, /maths turns thinking on or off, /exit leaves. Ctrl-C stops an answer.\n"
                       "For several lines, put \"\"\" before and after.\n", maths ? ", thinking" : "");
    gpu::hold(hold);                             // also reads the weights while the first question is typed
    for (string text; read_question(text);) {
        if (text.empty()) continue;
        if (text == "/exit" || text == "/quit") break;
        if (text == "/new") { turns.clear(); if (person) printf("Started over.\n"); continue; }
        if (text == "/maths") { maths = !maths; if (person) printf("Thinking is %s.\n", maths ? "on" : "off"); continue; }

        vector<int> question = {turn};
        append(question, tokenizer.encode("user\n" + text));
        append(question, {turn_end});
        append(question, tokenizer.encode("\n"));
        question.push_back(turn);
        append(question, tokenizer.encode("model\n"));

        // the whole conversation; if it is too long, without its oldest turns
        vector<int> all;
        size_t dropped = 0;
        for (;; ++dropped) {
            all = start();
            for (size_t i = dropped; i < turns.size(); ++i) append(all, turns[i]);
            append(all, question);
            if (int(all.size()) + reserve <= context || dropped == turns.size()) break;
        }
        if (int(all.size()) + reserve > context) {
            printf("That is too long: %zu tokens, and there is room for %d.\n", question.size(), context - reserve - int(start().size()));
            continue;
        }
        if (dropped) printf("(forgot the oldest %zu question%s to make room)\n", dropped, dropped > 1 ? "s" : "");
        turns.erase(turns.begin(), turns.begin() + dropped);

        // go back to where the cache and the conversation part; at least one token must be read again
        size_t same = 0;
        while (same < cached.size() && same + 1 < all.size() && cached[same] == all[same]) ++same;
        model.rewind(same);
        cached.resize(same);

        stop = 0;
        sigaction(SIGINT, &act, &normal);
        const int drafts = maths ? 6 : 2;
        const auto began = clock::now();
        vector<int> fresh = {model.next({all.begin() + same, all.end()})}, answer, shown;
        const double wait = std::chrono::duration<double>(clock::now() - began).count();
        const auto first = clock::now();
        cached = all;
        Printer out;
        bool thinking = false, done = false, full = false;
        int made = 0;
        while (true) {
            for (int token : fresh) {
                if (model.ends(token) || token == tool) { done = true; break; }
                ++made;
                answer.push_back(token);
                if (token == channel) { thinking = true; out.style(true); }
                else if (token == channel_end) { thinking = false; out.end(); if (made > 4) printf("\n\n"); }
                else {
                    if (!thinking) shown.push_back(token);     // the next question will not include the thoughts
                    out.add(model.text(token));
                }
            }
            full = model.seen + drafts + 1 >= context;
            if (done || stop || full) break;
            const int last = fresh.back();
            fresh = model.next_few(last, drafts);
            cached.push_back(last);
            cached.insert(cached.end(), fresh.begin(), fresh.end() - 1);
        }
        const double writing = std::chrono::duration<double>(clock::now() - first).count();
        sigaction(SIGINT, &normal, nullptr);
        gpu::hold(hold);
        out.end();
        printf("\n");
        if (full) printf("(stopped: no room left)\n");
        if (person) printf("%s[%d tokens, %.0f tok/s, first after %.1f s]%s\n", out.colour ? "\033[2m" : "", made,
                           made > 1 ? (made - 1) / writing : 0, wait, out.colour ? "\033[0m" : "");
        if (log) {
            std::ofstream f(log, std::ios::app);
            for (int t : all) f << t << ' ';
            f << "| ";
            for (int t : answer) f << t << ' ';
            f << '\n';
        }
        append(question, shown);
        question.push_back(turn_end);
        append(question, tokenizer.encode("\n"));
        turns.push_back(question);
    }
    if (person) printf("\n");
    return 0;
}
