"""Check the web server: the model must see what Gemma's own chat template would give it, answer as it does with an
empty cache, survive a stopped answer, and refuse other websites.

  python check_server.py MODEL.gguf          (needs jinja2)
"""
import http.client
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import jinja2

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from gguf_reader import GGUF  # noqa: E402

path, port, failed = sys.argv[1], 9948, 0
engine = os.environ.get("ENGINE", str(HERE / "gemma"))
meta = GGUF(path).meta
words = meta["tokenizer.ggml.tokens"]
template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(meta["tokenizer.chat_template"])
text = lambda ids: "".join(words[i] for i in ids).replace("\u2581", " ")


def check(ok, what):
    global failed
    failed += not ok
    print("OK  " if ok else "FAIL", what, flush=True)


def call(method, where, body=None, **headers):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request(method, where, json.dumps(body) if isinstance(body, dict) else body, {k.replace("_", "-"): v for k, v in headers.items()})
    r = c.getresponse()
    return r.status, r.read()


def ask(messages, think=False, stop_after=None, on_event=None, **more):
    """Returns (thoughts, content, last event)."""
    body = {"messages": messages, "stream": True, "temperature": 0, "chat_template_kwargs": {"enable_thinking": think}, **more}
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request("POST", "/v1/chat/completions", json.dumps(body), {"X-Conversation-Id": "talk 1"})
    r = c.getresponse()
    assert r.status == 200, r.read()
    thoughts, content, last, n = "", "", None, 0
    for line in r:
        if not line.startswith(b"data: {"):
            continue
        last = json.loads(line[6:])
        delta = last["choices"][0]["delta"]
        thoughts += delta.get("reasoning_content") or ""
        content += delta.get("content") or ""
        n += 1
        if on_event:
            on_event(last, thoughts, content)
        if stop_after and n >= stop_after:
            break
    r.close(), c.close()
    return thoughts, content, last


with tempfile.TemporaryDirectory() as folder:
    log = Path(folder) / "log"
    env = {**os.environ, "KV32": "1", "PORT": str(port), "CHAT_LOG": str(log)}       # 32 bits: both ways must give the same tokens
    server = subprocess.Popen([engine, path, "chat", "web"], env=env, stdout=subprocess.DEVNULL)
    try:
        for _ in range(100):
            try:
                if call("GET", "/health")[0] == 200:
                    break
            except OSError:
                time.sleep(0.1)
        rounds = lambda: [[[int(t) for t in part.split()] for part in line.split("|")] for line in log.read_text().splitlines()]

        def same(name, messages, think, limit=150, **more):
            want = template.render(messages=messages, bos_token="<bos>", add_generation_prompt=True, enable_thinking=think)
            thoughts, content, last = ask(messages, think, max_tokens=limit, **more)
            saw, answer = rounds()[-1]
            fresh = subprocess.run([engine, path, "ids", str(len(answer)), *map(str, saw)], text=True, capture_output=True, check=True,
                                   env={**os.environ, "KV32": "1", "DRAFTS": "2"}).stdout.split()
            a, b = text(saw) == want, [int(t) for t in fresh] == answer
            t = last["timings"]
            check(a and b, f"{name}: {len(saw)} tokens, {t['cache_n']} already read, {len(answer)} written; format {'matches' if a else 'DIFFERS'}, "
                           f"fresh start {'gives the same' if b else 'DIFFERS'}")
            if not a:
                print("  saw ", repr(text(saw))[-300:], "\n  want", repr(want)[-300:])
            return thoughts, content, last

        U, A = (lambda s: {"role": "user", "content": s}), (lambda s: {"role": "assistant", "content": s})
        talk = [{"role": "system", "content": " Answer briefly. "}, U("Hi! My name is Asha.")]
        for q in ("Write a haiku\n\n  about tea <turn|> and rain. 🍵", "What is my name?"):
            talk += [A(same("chat", talk, False)[1]), U(q)]
        _, name, _ = same("chat", talk, False)
        check("Asha" in name, f"it remembers: {name!r}")
        thoughts, content, _ = same("thinking", [U("What is 17 * 23?")], True, 900)
        check("391" in content and thoughts and "thought" != thoughts[:7] and "channel" not in thoughts + content, f"thoughts apart from the answer: {thoughts[:30]!r}, {content[:40]!r}")
        same("thinking, with a system message", talk[:2], True)
        same("text in parts, two answers in a row", [{"role": "user", "content": [{"type": "text", "text": "Count to three."}]}, A("One,"), A("two,"), U("Go on.")], False)
        long = (HERE / "gemma.cpp").read_text()[:9000]
        seen = []
        same("long", [U("What does this do?\n" + long)], False, 60, on_event=lambda e, *_: seen.append(e.get("prompt_progress", {}).get("processed")))
        check(len({s for s in seen if s}) >= 4, f"progress while reading: {[s for s in seen if s is not None]}")

        # an answer cut off in the middle, in three ways; what follows must not notice
        ask([U("Write a long story.")], stop_after=30)
        t = time.time()
        same("after a closed page", talk[:2], False)
        done = []
        thread = threading.Thread(target=lambda: done.append(ask([U("Write a long story about the sea.")])))
        thread.start()
        time.sleep(1.5)
        other = call("DELETE", "/v1/stream?conv_id=somebody")[0], json.loads(call("GET", "/slots")[1])[0]["is_processing"]
        call("DELETE", "/v1/stream?conv_id=talk%201")
        thread.join(5)
        check(other == (200, True) and bool(done), f"stop button: {len(done[0][1]) if done else 0} characters; it ignores another chat's stop")
        same("after the stop button", talk[:4], False)

        ended = []
        def skip(event, thoughts, content):
            if len(thoughts) > 60 and not ended:
                ended.append(json.loads(call("POST", "/v1/chat/completions/control", {"id": event["id"], "action": "reasoning_end"})[1])["success"])
        thoughts, content, last = ask([U("A train leaves at 9:40 and arrives at 13:05. How long is the trip?")], True, on_event=skip, max_tokens=600)
        check(ended == [True] and len(thoughts) < 400 and "3" in content, f"skip thinking: {len(thoughts)} characters of thoughts, then {content[:50]!r}")
        thoughts, content, _ = ask([U("A train leaves at 9:40 and arrives at 13:05. How long is the trip?")], True, thinking_budget_tokens=40, max_tokens=600)
        check(60 < len(thoughts) < 300 and "3" in content, f"at most 40 tokens of thinking: {len(thoughts)} characters, then {content[:50]!r}")
        same("after skipped thinking", talk[:2], False)

        whole = json.loads(call("POST", "/v1/chat/completions", {"messages": talk[:2], "temperature": 0})[1])
        check(whole["choices"][0]["message"]["content"] == ask(talk[:2])[1], "one reply instead of a stream gives the same text")
        _, begun, _ = ask([U("Count from 1 to 20.")], max_tokens=10)
        _, rest, last = ask([U("Count from 1 to 20."), A(begun)], continue_final_message=True)
        check("20" in rest and not rest.startswith("1,"), f"continue: {begun!r} then {rest[:20]!r}")
        two = [ask(talk[:2], temperature=1, seed=7)[1] for _ in range(2)]
        check(two[0] == two[1], "the same seed gives the same text")
        pair = {}
        threads = [threading.Thread(target=lambda i=i: pair.update({i: ask([U(f"Say the number {i} and nothing else.")])[1]})) for i in (4, 8)]
        [t.start() for t in threads], [t.join() for t in threads]
        check("4" in pair[4] and "8" in pair[8], f"two questions at once: {pair}")

        chat = {"messages": [U("hi")], "max_tokens": 1}
        for want, what, got in (
            (400, "broken JSON", call("POST", "/v1/chat/completions", "{bad")),
            (400, "a list instead of an object", call("POST", "/v1/chat/completions", "[1]")),
            (400, "no messages", call("POST", "/v1/chat/completions", {"messages": []})),
            (400, "an image", call("POST", "/v1/chat/completions", {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]})),
            (400, "too long", call("POST", "/v1/chat/completions", {"messages": [U("word " * 9000)]})),
            (403, "a question from another website", call("POST", "/v1/chat/completions", chat, Origin="https://example.com")),
            (403, "a name that points here", call("GET", "/props", Host=f"example.com:{port}")),
            (404, "a file outside the page", call("GET", "/../kernels.metal")),
            (404, "a missing file", call("GET", "/nothing.js")),
            (200, "a question from its own page", call("POST", "/v1/chat/completions", chat, Origin=f"http://127.0.0.1:{port}")),
            (200, "the page", call("GET", "/")),
        ):
            check(got[0] == want, f"{what}: {got[0]}")
        check(server.poll() is None, "the server is still running")
    finally:
        server.terminate()
sys.exit(bool(failed))
