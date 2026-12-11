#!/usr/bin/env python3
"""Small OpenAI-compatible decode-speed bench for local llama.cpp servers.

Usage:
  python3 scripts/bench_local.py --model qwen4-obliterated --prompt prose
  python3 scripts/bench_local.py --model qwen4-obliterated --prompt code --temperature 0 --repeat 3
"""
import argparse
import json
import os
import sys
import time
import urllib.request

API_KEY_FILE = os.environ.get(
    "QWEN4_API_KEY_FILE", os.path.expanduser("~/.apps/llama.cpp/.api-key")
)


def auth_headers():
    headers = {"Content-Type": "application/json"}
    try:
        with open(API_KEY_FILE) as f:
            key = f.read().strip()
        if key:
            headers["Authorization"] = f"Bearer {key}"
    except OSError:
        pass
    return headers


def slot_busy(url):
    """Warn if the single server slot is already processing (e.g. Pi is live).

    The server runs --parallel 1, so a bench started during a Pi session just
    queues — flag it instead of silently measuring contention below.
    """
    try:
        req = urllib.request.Request(url + "/slots", headers=auth_headers())
        with urllib.request.urlopen(req, timeout=5) as r:
            slots = json.load(r)
        return any(s.get("is_processing") for s in slots if isinstance(s, dict))
    except Exception:
        return False


def visible_text(message):
    """Reasoning models may spend the whole token budget 'thinking', leaving
    content empty — surface reasoning_content instead of reporting ''."""
    content = message.get("content") or ""
    if content:
        return content
    reasoning = message.get("reasoning_content") or ""
    if reasoning:
        return f"[reasoning-only, no visible answer yet; raise --max-tokens]\n{reasoning}"
    return ""

PROSE = "Explain why the sky is blue in about 100 words."

CODE = """Rewrite each function below with type hints and a one-line docstring. Keep the bodies identical.

def process(rows, threshold):
    result = []
    for row in rows:
        value = row.get('value', 0)
        if value > threshold:
            result.append((row['id'], value))
    return sorted(result, key=lambda x: x[1], reverse=True)

def summarize(items):
    total = 0
    counts = {}
    for item in items:
        total += item['amount']
        counts[item['kind']] = counts.get(item['kind'], 0) + 1
    return total, counts
"""

CHAT = "Hi! I'm setting up a new laptop. Give me three practical tips for keeping a local AI coding setup fast, in one short paragraph."

PROMPTS = {"prose": PROSE, "code": CODE, "chat": CHAT}


def once(url, model, prompt, max_tokens, temperature):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0,
    }).encode()
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=body,
        headers=auth_headers(),
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        data = json.load(r)
    dt = time.time() - t0
    n = data.get("usage", {}).get("completion_tokens", 0)
    text = visible_text(data.get("choices", [{}])[0].get("message", {}))
    return n, dt, (n / dt if dt else 0), text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080")
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", choices=list(PROMPTS), default="prose")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--repeat", type=int, default=1)
    a = ap.parse_args()

    if slot_busy(a.url):
        print(
            "warning: server slot is busy (Pi session live?) — this bench will "
            "queue behind it and under-report speed",
            file=sys.stderr,
        )
    print(f"model={a.model} prompt={a.prompt} max_tokens={a.max_tokens}")
    rates = []
    for i in range(a.repeat):
        n, dt, tps, text = once(a.url, a.model, PROMPTS[a.prompt], a.max_tokens, a.temperature)
        rates.append(tps)
        print(f"  run {i + 1}: {n} tokens / {dt:.2f}s = {tps:.2f} tok/s")
        if i == 0:
            print("  reply:", repr(text[:160]))
    if len(rates) > 1:
        print(f"  mean: {sum(rates)/len(rates):.2f} tok/s")


if __name__ == "__main__":
    main()
