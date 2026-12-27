// The web server. A browser asks for the page's files, then sends the whole conversation with every question and
// reads the answer as it is written, one "data: {...}" line per round ("server-sent events").
//
// The server keeps no conversations: the page does. All it remembers is which tokens are in the model's cache,
// so that only the new part of a conversation has to be read.
//
// Every connection gets its own thread, because the page must be able to say "stop" while an answer is being
// written. There is one model, so answers wait for each other.
#include "server.h"
#include "chat.h"
#include "sampler.h"
#import <Foundation/Foundation.h>
#include <arpa/inet.h>
#include <atomic>
#include <chrono>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <netinet/in.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace fs = std::filesystem;
using std::string, std::vector;
using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// ---- JSON, with Apple's reader and writer

static NSString * ns(const string & s) {
    NSString * text = [[NSString alloc] initWithBytes:s.data() length:s.size() encoding:NSUTF8StringEncoding];
    return text ? text : @"\uFFFD";              // not valid text: the usual question mark in a diamond
}
static string json(id value) {
    NSData * d = [NSJSONSerialization dataWithJSONObject:value options:NSJSONWritingWithoutEscapingSlashes error:nil];
    return string(static_cast<const char *>(d.bytes), d.length);
}
static NSDictionary * dictionary(id v) { return [v isKindOfClass:NSDictionary.class] ? v : nil; }
static NSString * words(id v) { return [v isKindOfClass:NSString.class] ? v : nil; }
static double number(id v, double otherwise) { return [v isKindOfClass:NSNumber.class] ? [v doubleValue] : otherwise; }

// ---- HTTP

struct Request {
    string method, path, query, body;
    std::map<string, string> headers;            // names in lower case
    string header(const string & name) const { const auto h = headers.find(name); return h == headers.end() ? "" : h->second; }
};

struct Connection {
    int fd;
    bool alive = true;

    void send(const string & s) {
        for (size_t at = 0; alive && at < s.size();) {
            const ssize_t n = ::send(fd, s.data() + at, s.size() - at, 0);
            if (n <= 0) alive = false; else at += n;
        }
    }
    // Has the browser hung up? That is how the page's stop button reaches us.
    bool gone() {
        char c;
        const ssize_t n = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0 || (n < 0 && errno != EAGAIN && errno != EINTR)) alive = false;
        return !alive;
    }
    void reply(int status, const string & body, const string & type = "application/json", const string & extra = "") {
        const char * name = status == 200 ? "OK" : status == 400 ? "Bad Request" : status == 403 ? "Forbidden" : "Not Found";
        send("HTTP/1.1 " + std::to_string(status) + " " + name + "\r\nContent-Type: " + type + "\r\nContent-Length: " +
             std::to_string(body.size()) + "\r\nConnection: close\r\n" + extra + "\r\n" + body);
    }
    void error(int status, NSString * message, NSString * kind = @"invalid_request_error", NSDictionary * more = @{}) {
        NSMutableDictionary * e = [@{@"code": @(status), @"message": message, @"type": kind} mutableCopy];
        [e addEntriesFromDictionary:more];
        reply(status, json(@{@"error": e}));
    }
    bool receive(Request & r) {
        string all;
        char part[65536];
        size_t head;
        while ((head = all.find("\r\n\r\n")) == string::npos) {
            const ssize_t n = recv(fd, part, sizeof part, 0);
            if (n <= 0 || all.size() > 65536) return false;
            all.append(part, n);
        }
        size_t line = all.find("\r\n");
        const string first = all.substr(0, line);
        const size_t a = first.find(' '), b = first.rfind(' ');
        if (a == string::npos || a == b) return false;
        r.method = first.substr(0, a);
        r.path = first.substr(a + 1, b - a - 1);
        const size_t q = r.path.find('?');
        if (q != string::npos) { r.query = r.path.substr(q + 1); r.path.resize(q); }
        while (line < head) {
            const size_t from = line + 2, to = all.find("\r\n", from), colon = all.find(':', from);
            if (colon < to) {
                string name = all.substr(from, colon - from);
                for (char & c : name) c = tolower(c);
                const size_t value = all.find_first_not_of(' ', colon + 1);
                r.headers[name] = all.substr(value, to - value);
            }
            line = to;
        }
        const size_t length = strtoul(r.header("content-length").c_str(), nullptr, 10);
        if (length > 16 << 20) return false;
        if (r.header("expect") == "100-continue") send("HTTP/1.1 100 Continue\r\n\r\n");
        r.body = all.substr(head + 4);
        while (r.body.size() < length) {
            const ssize_t n = recv(fd, part, sizeof part, 0);
            if (n <= 0) return false;
            r.body.append(part, n);
        }
        return true;
    }
};

// ---- The answers

class Server {
public:
    Server(Gemma & m, const Tokenizer & t, int c, bool think, double seconds, const string & folder)
        : model(m), tokenizer(t), context(c), maths(think), hold(seconds), page(fs::canonical(folder)) {}

    void handle(int fd) {
        Connection c{fd};
        Request r;
        if (!c.receive(r)) return;
        // Any website you visit can send requests to this Mac. Only this server's own page, and programs, may.
        const string host = r.header("host"), name = host.substr(0, host.rfind(':')), origin = r.header("origin");
        if ((name != "localhost" && name != "127.0.0.1") || (!origin.empty() && origin != "http://" + host)) return c.error(403, @"only for pages from this server");

        const bool get = r.method == "GET", post = r.method == "POST";
        if (post && (r.path == "/v1/chat/completions" || r.path == "/chat/completions")) return answer(c, r);
        if (post && r.path == "/v1/chat/completions/control") return control(c, r);
        if (r.method == "DELETE" && r.path == "/v1/stream") return cancel(c, r);
        if (post && r.path == "/v1/streams/lookup") return c.reply(200, "[]");        // no answer survives a closed page
        if (post && r.path == "/tokenize") return tokenize(c, r);
        if (get && r.path == "/tools") return c.error(403, @"this feature is disabled", @"feature_disabled");
        if (get && r.path == "/health") return c.reply(200, "{\"status\":\"ok\"}");
        if (get && r.path == "/slots") return c.reply(200, json(@[@{@"id": @0, @"n_ctx": @(context), @"is_processing": @(busy.load())}]));
        if (get && r.path == "/props") return props(c);
        if (get && (r.path == "/v1/models" || r.path == "/models")) return models(c);
        if (get) return file(c, r.path);
        c.error(404, @"no such address", @"not_found_error");
    }

private:
    Gemma & model;
    const Tokenizer & tokenizer;
    const int context;
    const bool maths;                            // think unless the page says otherwise
    const double hold;                           // seconds to keep the model in memory after an answer
    const fs::path page;
    NSString * const title = @"gemma-4-E2B-it-qat-UD-Q4_K_XL";

    std::mutex one_answer;                       // held while the model works; also guards `cached`
    vector<int> cached;                          // what the model has read
    std::atomic<bool> busy = false, stop = false, enough_thinking = false;
    std::mutex names;                            // guards the next two: whose answer is being written
    string answer_id, conversation;

    void file(Connection & c, const string & path) {
        static const std::map<string, string> types = {
            {".html", "text/html; charset=utf-8"}, {".js", "application/javascript"}, {".mjs", "application/javascript"}, {".css", "text/css"},
            {".json", "application/json"}, {".webmanifest", "application/manifest+json"}, {".svg", "image/svg+xml"}, {".png", "image/png"},
            {".ico", "image/x-icon"}, {".woff2", "font/woff2"}, {".wasm", "application/wasm"}};
        std::error_code e;
        const fs::path f = fs::canonical(page / (path == "/" ? "index.html" : path.substr(1)), e);
        // `canonical` has followed every ".." and link, so this keeps requests inside the folder
        if (e || f.string().rfind(page.string() + "/", 0) != 0 || !fs::is_regular_file(f)) return c.error(404, @"no such file", @"not_found_error");
        std::ifstream in(f, std::ios::binary);
        const auto type = types.find(f.extension());
        // names under "immutable" contain a hash of the contents, so the browser may keep those files
        string extra = path.find("/immutable/") != string::npos ? "Cache-Control: public, max-age=31536000, immutable\r\n" : "Cache-Control: no-cache\r\n";
        if (f.extension() == ".html") extra += "Cross-Origin-Embedder-Policy: credentialless\r\nCross-Origin-Opener-Policy: same-origin\r\n";
        c.reply(200, string((std::istreambuf_iterator<char>(in)), {}), type == types.end() ? "application/octet-stream" : type->second, extra);
    }

    void props(Connection & c) {
        const Sampler s;
        c.reply(200, json(@{
            @"default_generation_settings": @{@"n_ctx": @(context), @"params": @{@"temperature": @(s.temperature), @"top_k": @(s.top_k),
                @"top_p": @(s.top_p), @"min_p": @0, @"max_tokens": @-1, @"n_predict": @-1, @"samplers": @[@"top_k", @"top_p", @"temperature"]}},
            @"total_slots": @1, @"model_alias": title, @"model_path": [title stringByAppendingString:@".gguf"], @"model_ftype": @"Q4_0",
            @"modalities": @{@"vision": @NO, @"audio": @NO, @"video": @NO}, @"endpoint_slots": @YES, @"ui": @YES, @"ui_settings": @{},
            @"chat_template": ns(std::get<string>(model.file().meta.at("tokenizer.chat_template"))), @"chat_template_caps": @{@"supports_system_role": @YES, @"supports_tools": @NO, @"supports_tool_calls": @NO},
            @"bos_token": @"<bos>", @"eos_token": @"<eos>", @"build_info": @"gemma-m1-engine", @"cors_proxy_enabled": @NO}));
    }

    void models(Connection & c) {
        c.reply(200, json(@{@"object": @"list", @"data": @[@{@"id": title, @"object": @"model", @"created": @0, @"owned_by": @"gemma-m1-engine",
            @"architecture": @{@"input_modalities": @[@"text"], @"output_modalities": @[@"text"]}, @"meta": @{@"n_ctx": @(context), @"n_vocab": @(model.n_words())}}]}));
    }

    void tokenize(Connection & c, const Request & r) {
        NSString * text = words(parse(r)[@"content"]);
        if (!text) return c.error(400, @"\"content\" must be text");
        NSMutableArray * out = [NSMutableArray array];
        for (int t : tokenizer.encode(text.UTF8String)) [out addObject:@(t)];
        c.reply(200, json(@{@"tokens": out}));
    }

    // The page's "skip thinking" button
    void control(Connection & c, const Request & r) {
        NSDictionary * body = parse(r);
        std::lock_guard lock(names);
        const bool ours = busy && words(body[@"id"]) && answer_id == words(body[@"id"]).UTF8String;
        if (ours) enough_thinking = true;
        c.reply(200, json(@{@"success": @(ours)}));
    }

    void cancel(Connection & c, const Request & r) {
        const string key = "conv_id=";
        const size_t at = r.query.find(key);
        const string who = at == string::npos ? "" : ns(r.query.substr(at + key.size(), r.query.find('&', at) - at - key.size())).stringByRemovingPercentEncoding.UTF8String ?: "";
        std::lock_guard lock(names);
        if (busy && !who.empty() && who == conversation) stop = true;
        c.reply(200, "{\"success\":true}");
    }

    static NSDictionary * parse(const Request & r) {
        return dictionary([NSJSONSerialization JSONObjectWithData:[NSData dataWithBytes:r.body.data() length:r.body.size()] options:0 error:nil]);
    }

    // The conversation as tokens, in Gemma's format. Returns what is wrong with it, or nil.
    NSString * format(NSArray * messages, bool think, bool unfinished, vector<int> & all) const {
        const int turn = tokenizer.id("<|turn>"), turn_end = tokenizer.id("<turn|>");
        NSCharacterSet * space = NSCharacterSet.whitespaceAndNewlineCharacterSet;
        auto add = [&](const string & s) { const auto t = tokenizer.encode(s); all.insert(all.end(), t.begin(), t.end()); };
        all = {tokenizer.id("<bos>")};
        string open;                             // the role whose turn is not closed yet
        auto close = [&] { if (!open.empty()) { all.push_back(turn_end); add("\n"); open.clear(); } };
        for (NSUInteger i = 0; i < messages.count; ++i) {
            NSDictionary * m = dictionary(messages[i]);
            NSString * role = words(m[@"role"]);
            if ([role isEqual:@"developer"]) role = @"system";
            const bool model_turn = [role isEqual:@"assistant"];
            if (!model_turn && ![role isEqual:@"user"] && ![role isEqual:@"system"]) return @"only system, user and assistant messages are supported";
            NSMutableString * text = [NSMutableString string];
            id content = m[@"content"];
            if (words(content)) [text appendString:content];
            else if ([content isKindOfClass:NSArray.class]) {
                for (id part in content) {
                    NSString * t = words(dictionary(part)[@"text"]);
                    if (!t) return @"this engine reads only text: no images, audio or files";
                    [text appendString:[t stringByTrimmingCharactersInSet:space]];
                }
            }
            string clean = [text stringByTrimmingCharactersInSet:space].UTF8String;
            const bool first_system = i == 0 && [role isEqual:@"system"];
            if (i == 0 && think) {               // the switch for thinking comes first in the system turn
                const auto t = tokenizer.encode("<|turn>system\n<|think|>\n", true);
                all.insert(all.end(), t.begin(), t.end());
                open = "system";
                if (!first_system) close();
            }
            if (!(model_turn && open == "model") && !(first_system && think)) {      // two answers in a row share a turn
                close();
                open = model_turn ? "model" : role.UTF8String;
                all.push_back(turn);
                clean = open + "\n" + clean;
            }
            add(clean);
            if (!model_turn) close();
        }
        if (unfinished && open == "model") return nil;       // the page's "continue" button: go on where the last answer stopped
        close();
        all.push_back(turn);
        add("model\n");
        return nil;
    }

    void answer(Connection & c, const Request & r) {
        NSDictionary * body = parse(r);
        NSArray * messages = body[@"messages"];
        if (![messages isKindOfClass:NSArray.class] || !messages.count) return c.error(400, @"the request must be JSON with a list of \"messages\"");
        const bool think = number(dictionary(body[@"chat_template_kwargs"])[@"enable_thinking"], maths) != 0;
        const bool stream = number(body[@"stream"], 0) != 0;
        vector<int> all;
        if (NSString * wrong = format(messages, think, number(body[@"continue_final_message"], 0) != 0, all)) return c.error(400, wrong);
        if (int(all.size()) + 64 > context)
            return c.error(400, [NSString stringWithFormat:@"The conversation is %zu tokens long and there is room for %d. Start a new one.", all.size(), context],
                           @"exceed_context_size_error", @{@"n_prompt_tokens": @(all.size()), @"n_ctx": @(context)});
        const double limit = number(body[@"max_tokens"], -1);
        const double budget = number(body[@"thinking_budget_tokens"], -1);       // most tokens to think for; -1: no limit
        Sampler sampler;
        sampler.softcap = model.softcap;
        sampler.temperature = number(body[@"temperature"], sampler.temperature);
        sampler.top_p = number(body[@"top_p"], sampler.top_p);
        sampler.top_k = number(body[@"top_k"], sampler.top_k);
        if (sampler.top_k < 1 || sampler.top_k > 1000) sampler.top_k = 1000;                  // 0 means "all", but the rest never matters
        const double seed = number(body[@"seed"], -1);
        sampler.random.seed(seed < 0 || seed == UINT32_MAX ? std::random_device()() : uint64_t(seed));

        std::lock_guard one(one_answer);
        if (c.gone()) return;                    // gave up while waiting for another answer
        {
            std::lock_guard lock(names);
            answer_id = "chatcmpl-" + string(NSUUID.UUID.UUIDString.UTF8String);
            conversation = r.header("x-conversation-id");
            stop = enough_thinking = false;
            busy = true;
        }
        struct Done { Server & s; ~Done() { s.busy = false; gpu::hold(s.hold); } } finished{*this};

        // go back to where the cache and the conversation part; at least one token must be read again
        size_t same = 0;
        while (same < cached.size() && same + 1 < all.size() && cached[same] == all[same]) ++same;
        model.rewind(same);
        cached.resize(same);

        NSNumber * created = @(long(time(nullptr)));
        const auto began = Clock::now();
        double reading = 0, writing = 0;
        int made = 0, thought = 0;
        auto timings = [&] {
            const size_t read = cached.size() < all.size() ? cached.size() - same : all.size() - same;
            const int steps = std::max(made - 1, 0);         // the first token comes from reading the prompt
            return @{@"cache_n": @(same), @"prompt_n": @(read), @"prompt_ms": @(reading), @"prompt_per_token_ms": @(read ? reading / read : 0),
                     @"prompt_per_second": @(reading > 0 ? read * 1000 / reading : 0), @"predicted_n": @(made), @"predicted_ms": @(writing),
                     @"predicted_per_token_ms": @(steps ? writing / steps : 0), @"predicted_per_second": @(writing > 0 ? steps * 1000 / writing : 0)};
        };
        auto event = [&](NSDictionary * delta, NSString * reason, NSDictionary * more = @{}) {
            if (!stream) return;
            NSMutableDictionary * d = [@{@"choices": @[@{@"index": @0, @"delta": delta, @"finish_reason": reason ? reason : (id)NSNull.null}],
                @"created": created, @"id": ns(answer_id), @"model": title, @"object": @"chat.completion.chunk", @"timings": timings()} mutableCopy];
            [d addEntriesFromDictionary:more];
            c.send("data: " + json(d) + "\n\n");
        };
        auto progress = [&] {
            event(@{@"role": @"assistant", @"content": NSNull.null}, nil,
                  @{@"prompt_progress": @{@"total": @(all.size()), @"cache": @(same), @"processed": @(cached.size()), @"time_ms": @(long(reading))}});
        };
        if (stream) c.send("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n");
        progress();

        // Read a long conversation in pieces, to show progress and to notice the stop button. Each piece costs
        // about one extra token of writing (25 ms).
        const size_t piece = 1024;
        model.choose = nullptr;
        while (all.size() - cached.size() > piece) {
            model.next({all.begin() + cached.size(), all.begin() + cached.size() + piece});
            cached.insert(cached.end(), all.begin() + cached.size(), all.begin() + cached.size() + piece);
            reading = ms_since(began);
            progress();
            if (stop || c.gone()) return;
        }
        if (sampler.temperature > 0) model.choose = sampler;
        vector<int> fresh = {model.next({all.begin() + cached.size(), all.end()})}, answer;
        cached = all;
        reading = ms_since(began);
        progress();

        const int channel = tokenizer.id("<|channel>"), channel_end = tokenizer.id("<channel|>"), tool = tokenizer.id("<|tool_response>");
        const int drafts = think ? 6 : 2;
        const auto first = Clock::now();
        string waiting, shown, thoughts;         // text not sent yet; everything sent so far
        bool thinking = false, heading = false, done = false, full = false;
        auto flush = [&](bool everything) {
            if (heading) {                       // thoughts start with the word "thought" on its own line
                const size_t line = waiting.find('\n');
                if (line == string::npos && !everything) return;
                waiting.erase(0, line == string::npos ? line : line + 1);
                heading = false;
            }
            string & sent = thinking ? thoughts : shown;
            if (sent.empty()) waiting.erase(0, waiting.find_first_not_of(" \n"));
            const string now = waiting.substr(0, everything ? waiting.size() : whole_characters(waiting));
            waiting.erase(0, now.size());
            if (now.empty()) return;
            sent += now;
            event(@{thinking ? @"reasoning_content" : @"content": ns(now)}, nil);
        };
        auto take = [&](int token) {
            ++made;
            thought += thinking;
            answer.push_back(token);
            if (token == channel || token == channel_end) { flush(true); thinking = heading = token == channel; }
            else waiting += model.text(token);
        };
        while (true) {
            for (int token : fresh) {
                if (model.ends(token) || token == tool) { done = true; break; }
                if (limit >= 0 && made >= limit) { full = true; break; }
                take(token);
            }
            writing = ms_since(first);
            flush(false);
            full |= model.seen + drafts + 2 >= context;
            if (done || full || stop || c.gone()) break;
            const int last = fresh.back();
            if (thinking && (enough_thinking || (budget >= 0 && thought >= budget))) {
                fresh = {model.next({last, channel_end})};   // say for the model that its thoughts are over
                take(channel_end);
                cached.insert(cached.end(), {last, channel_end});
                continue;
            }
            fresh = model.next_few(last, drafts);
            cached.push_back(last);
            cached.insert(cached.end(), fresh.begin(), fresh.end() - 1);
        }
        flush(true);
        NSString * reason = full && !done ? @"length" : @"stop";
        NSDictionary * usage = @{@"completion_tokens": @(made), @"prompt_tokens": @(all.size()), @"total_tokens": @(all.size() + made),
                                 @"prompt_tokens_details": @{@"cached_tokens": @(same)}};
        if (stream) {
            event(@{}, reason, @{@"usage": usage});
            c.send("data: [DONE]\n\n");
        } else {
            NSMutableDictionary * message = [@{@"role": @"assistant", @"content": ns(shown)} mutableCopy];
            if (!thoughts.empty()) message[@"reasoning_content"] = ns(thoughts);
            c.reply(200, json(@{@"choices": @[@{@"index": @0, @"message": message, @"finish_reason": reason}], @"created": created, @"id": ns(answer_id),
                                @"model": title, @"object": @"chat.completion", @"usage": usage, @"timings": timings()}));
        }
        printf("%zu tokens in, %zu of them already read; %d out, %.0f tok/s, first after %.1f s%s\n", all.size(), same, made,
               writing > 0 ? (made - 1) * 1000 / writing : 0, reading / 1000, c.alive && !stop ? "" : " (stopped)");
        fflush(stdout);
        if (const char * log = getenv("CHAT_LOG")) {         // for check_server.py: the tokens the model saw, one line per answer
            std::ofstream f(log, std::ios::app);
            for (int t : all) f << t << ' ';
            f << "| ";
            for (int t : answer) f << t << ' ';
            f << '\n';
        }
    }
};

int serve(Gemma & model, const Tokenizer & tokenizer, int context, bool maths, double hold, const string & page, int port) {
    if (!fs::exists(fs::path(page) / "index.html")) {
        fprintf(stderr, "The chat page is missing. Copy it from your llama.cpp once, with: %s\n", (fs::path(page).parent_path() / "get_page.sh").c_str());
        return 1;
    }
    signal(SIGPIPE, SIG_IGN);                    // a closed browser tab is not a reason to quit
    const int door = socket(AF_INET, SOCK_STREAM, 0), yes = 1;
    setsockopt(door, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof yes);
    sockaddr_in where = {};
    where.sin_family = AF_INET;
    where.sin_port = htons(port);
    where.sin_addr.s_addr = htonl(INADDR_LOOPBACK);          // this Mac only, not the network
    if (bind(door, reinterpret_cast<sockaddr *>(&where), sizeof where) || listen(door, 64)) {
        fprintf(stderr, "cannot use port %d: %s\n", port, strerror(errno));
        return 1;
    }
    model.next({2, 818, 5279});                  // warm-up: brings the weights into memory before the first question
    model.rewind(0);
    static Server server(model, tokenizer, context, maths, hold, page);
    gpu::hold(hold);        // outlives the threads
    const string address = "http://localhost:" + std::to_string(port);
    printf("Gemma 4 E2B%s at %s. Ctrl-C stops it.\n", maths ? ", thinking" : "", address.c_str());
    fflush(stdout);
    if (isatty(STDOUT_FILENO)) (void)!system(("open " + address).c_str());
    while (true) {
        const int fd = accept(door, nullptr, nullptr);
        if (fd < 0) continue;
        std::thread([fd] {
            @autoreleasepool { server.handle(fd); }
            close(fd);
        }).detach();
    }
}
