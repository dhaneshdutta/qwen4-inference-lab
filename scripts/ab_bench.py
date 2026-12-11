#!/usr/bin/env python3
"""Interleaved A/B harness for Qwen4 llama.cpp tuning (see README 'Method notes').

The starter is never modified during experiments: candidates are injected via
QWEN4_EXTRA, servers are started detached and killed by comm name, warmup runs
are discarded, and confirmation runs interleave base/candidate (AB/BA).
Modes: screen1/screen2/screen3 (sequential screens — never adopt from these),
confirm_poll0 / confirm_prefill / confirm_dio / build13171 (interleaved
confirmations), reuse (cache-reuse probe). Env: QWEN4_STARTER, AB_LOG_DIR."""
import json, os, re, signal, subprocess, sys, time, urllib.request, urllib.error

STARTER = os.environ.get("QWEN4_STARTER", os.path.expanduser("~/.apps/llama.cpp/start-qwen4.sh"))
KEY = open(os.path.expanduser("~/.apps/llama.cpp/.api-key")).read().strip()
BASE = "http://127.0.0.1:8080"
MODEL = "qwen4-obliterated"
HDR = {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}"}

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

BLOCK = ("def compute(items, limit):\n"
         "    out = []\n"
         "    for item in items:\n"
         "        if item.value > limit and item.valid:\n"
         "            out.append(item.value * 2)\n"
         "    return sorted(out)\n")

def run(cmd, timeout=30):
    try:
        r = subprocess.run(cmd, shell=True, text=True, capture_output=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

def pids_by_comm():
    out = run("ps -eo pid=,comm=")
    pids = []
    for line in out.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[1] in ("llama-server", "bel-server"):
            pids.append(int(parts[0]))
    return pids

def port_free():
    try:
        req = urllib.request.Request(BASE + "/v1/models", headers=HDR)
        with urllib.request.urlopen(req, timeout=2) as r:
            r.read(10)
        return False
    except Exception:
        return True

def vram():
    o = run("nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader,nounits")
    return o.strip().replace("\n", "; ")

def kill_servers():
    pids = pids_by_comm()
    for p in pids:
        try: os.kill(p, signal.SIGTERM)
        except ProcessLookupError: pass
    for _ in range(30):
        if not pids_by_comm() and port_free():
            time.sleep(1)
            return True
        time.sleep(1)
    for p in pids_by_comm():
        try: os.kill(p, signal.SIGKILL)
        except ProcessLookupError: pass
    time.sleep(3)
    return port_free()

def start(extra, tag):
    assert kill_servers(), "could not free port"
    logpath = os.path.join(os.environ.get("AB_LOG_DIR", "/tmp"), f"qwen4-ab-{tag}.log")
    lf = open(logpath, "ab", buffering=0)
    env = dict(os.environ, QWEN4_EXTRA=extra)
    proc = subprocess.Popen([STARTER], stdout=lf, stderr=lf, env=env,
                            start_new_session=True, stdin=subprocess.DEVNULL)
    t0 = time.time()
    while time.time() - t0 < 300:
        if proc.poll() is not None:
            tail = run(f"tail -25 {logpath}")[-1500:]
            raise RuntimeError(f"server exited rc={proc.returncode}\n{tail}")
        try:
            req = urllib.request.Request(BASE + "/v1/models", headers=HDR)
            with urllib.request.urlopen(req, timeout=3) as r:
                body = r.read().decode(errors="ignore")
            if MODEL in body:
                return logpath, time.time() - t0
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f"server did not come up; log tail:\n{run('tail -25 '+logpath)[-1500:]}")

def chat(prompt, max_tokens, temperature=0):
    body = json.dumps({"model": MODEL, "messages": [{"role": "user", "content": prompt}],
                       "max_tokens": max_tokens, "temperature": temperature,
                       "top_p": 1.0, "top_k": 0, "min_p": 0}).encode()
    req = urllib.request.Request(BASE + "/v1/chat/completions", data=body, headers=HDR)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1200) as r:
        data = json.load(r)
    dt = time.time() - t0
    u = data.get("usage", {})
    return dt, u.get("prompt_tokens", 0), u.get("completion_tokens", 0), data

def log_offset(path):
    try: return os.path.getsize(path)
    except OSError: return 0

def last_prompt_eval(path, off):
    try:
        with open(path, "rb") as f:
            f.seek(off)
            txt = f.read().decode(errors="ignore")
    except OSError:
        return None, None
    tps = None; toks = None
    for m in re.finditer(r"prompt eval time =\s*([\d.]+) ms /\s*(\d+) tokens \(.*?,\s*([\d.]+) tokens per second\)", txt):
        toks = int(m.group(2)); tps = float(m.group(3))
    return toks, tps

def decode_bench(tag, runs=2, warmup=True):
    if warmup:
        dt, pt, ct, _ = chat(CODE, 512)
        print(f"[{tag}] warmup(discarded): {ct}tok/{dt:.1f}s={ct/dt:.2f} tok/s", flush=True)
    rates = []
    for i in range(runs):
        dt, pt, ct, _ = chat(CODE, 512)
        r = ct / dt if dt else 0
        rates.append(r)
        print(f"[{tag}] decode run{i+1}: {ct}tok/{dt:.1f}s={r:.2f} tok/s", flush=True)
    return rates

def prefill_bench(tag, logpath, tokens=20000):
    text = "Explain this code briefly:\n" + BLOCK * (tokens // 62)
    off = log_offset(logpath)
    dt, pt, ct, _ = chat(text, 16)
    toks, tps = last_prompt_eval(logpath, off)
    print(f"[{tag}] prefill: prompt_tokens={pt} wall={dt:.1f}s log_processed={toks} log_tps={tps}", flush=True)
    return toks, tps, dt

def bench_config(name, extra, decode_runs=2, do_prefill=True):
    print(f"\n=== {name} extra={extra!r} ===", flush=True)
    logpath, load_s = start(extra, name)
    print(f"[{name}] up in {load_s:.0f}s vram(used,free MiB)={vram()}", flush=True)
    rates = decode_bench(name, runs=decode_runs)
    pf = None
    if do_prefill:
        pf = prefill_bench(name, logpath)
    print(f"RESULT {name}: decode={rates} mean={sum(rates)/len(rates):.2f} prefill={pf} vram={vram()}", flush=True)
    return rates, pf

def confirm_pair(a_name, a_extra, b_name, b_extra, rounds=2, decode_runs=3):
    """Interleaved AB/BA decode-only confirmation. Warmup discarded per start."""
    results = {a_name: [], b_name: []}
    for r in range(rounds):
        order = [(a_name, a_extra), (b_name, b_extra)] if r % 2 == 0 else [(b_name, b_extra), (a_name, a_extra)]
        for name, extra in order:
            tag = f"{name}-r{r+1}"
            print(f"\n=== confirm {tag} extra={extra!r} ===", flush=True)
            logpath, load_s = start(extra, tag)
            rates = decode_bench(tag, runs=decode_runs)
            results[name].extend(rates)
            print(f"[{tag}] vram={vram()}", flush=True)
    for k, v in results.items():
        print(f"CONFIRM {k}: runs={[round(x,2) for x in v]} mean={sum(v)/len(v):.2f} min={min(v):.2f} max={max(v):.2f}", flush=True)
    return results

def tail_edit_test(tag, logpath):
    """Insert ~1k tokens mid-prompt; measure how many tokens the server reprocesses."""
    pre = BLOCK * 160
    mid = "MARKER_XYZ = 12345\n"
    suf = BLOCK * 60
    q = "\nQuestion: what is MARKER_XYZ? Answer with the number only.\n"
    base_text = "Read carefully.\n" + pre + mid + suf + q
    ins = ("# INSERTED NOTE\n" + BLOCK * 16)
    edit_text = "Read carefully.\n" + pre + ins + mid + suf + q
    off = log_offset(logpath)
    dt, pt, ct, d = chat(base_text, 8)
    toks, tps = last_prompt_eval(logpath, off)
    print(f"[{tag}] tail-edit base: prompt_tokens={pt} processed={toks} tps={tps} wall={dt:.1f}s", flush=True)
    off = log_offset(logpath)
    dt, pt, ct, d = chat(edit_text, 8)
    toks, tps = last_prompt_eval(logpath, off)
    ans = d.get("choices", [{}])[0].get("message", {}).get("content")
    print(f"[{tag}] tail-edit edited(+~1k insert mid): prompt_tokens={pt} processed={toks} tps={tps} wall={dt:.1f}s ans={ans!r}", flush=True)
    return toks

def confirm_prefill_pair(a_name, a_extra, b_name, b_extra, rounds=2):
    results = {a_name: [], b_name: []}
    for r in range(rounds):
        order = [(a_name, a_extra), (b_name, b_extra)] if r % 2 == 0 else [(b_name, b_extra), (a_name, a_extra)]
        for name, extra in order:
            tag = f"{name}-pf{r+1}"
            print(f"\n=== prefill-confirm {tag} extra={extra!r} ===", flush=True)
            logpath, load_s = start(extra, tag)
            chat(CODE, 512)  # warmup, discarded
            toks, tps, wall = prefill_bench(tag, logpath)
            results[name].append(tps)
            print(f"[{tag}] vram={vram()}", flush=True)
    for k, v in results.items():
        print(f"PREFILL-CONFIRM {k}: runs={[round(x,1) for x in v if x]} mean={sum(v)/len(v):.1f}", flush=True)
    return results

SECRETS = ["alpha-7391", "bravo-4820", "charlie-9156", "delta-2073", "echo-6648"]

def needle_test(tag, logpath):
    parts = []
    total_blocks = 300
    for i in range(total_blocks):
        if i in (10, 80, 150, 220, 290):
            parts.append(f"IMPORTANT CODE: {SECRETS[(10,80,150,220,290).index(i)]}\n")
        parts.append(BLOCK)
    text = "".join(parts) + "\nList every IMPORTANT CODE value above, one per line, exactly as written. No other text.\n"
    off = log_offset(logpath)
    dt, pt, ct, d = chat(text, 256)
    msg = d.get("choices", [{}])[0].get("message", {})
    ans = (msg.get("content") or "") + "\n" + (msg.get("reasoning_content") or "")
    hits = [s for s in SECRETS if s in ans]
    print(f"[{tag}] needle: prompt_tokens={pt} hits={len(hits)}/5 {hits} wall={dt:.1f}s", flush=True)
    print(f"[{tag}] needle ans head: {ans[:300]!r}", flush=True)
    return len(hits)

def screen3():
    bench_config("dio", "--load-mode dio")
    bench_config("moe2944", "--moe-cache-mib 2944")
    print("\n=== q51kv extra='--cache-type-k q5_1 --cache-type-v q5_1' ===", flush=True)
    logpath, load_s = start("--cache-type-k q5_1 --cache-type-v q5_1", "q51kv")
    print(f"[q51kv] up in {load_s:.0f}s vram={vram()}", flush=True)
    rates = decode_bench("q51kv", runs=2)
    pf = prefill_bench("q51kv", logpath)
    needle_test("q51kv", logpath)
    print(f"RESULT q51kv: decode={rates} mean={sum(rates)/len(rates):.2f} prefill={pf} vram={vram()}", flush=True)

def confirm_full_pair(a_name, a_extra, b_name, b_extra, rounds=2, decode_runs=3):
    dec = {a_name: [], b_name: []}
    pf = {a_name: [], b_name: []}
    for r in range(rounds):
        order = [(a_name, a_extra), (b_name, b_extra)] if r % 2 == 0 else [(b_name, b_extra), (a_name, a_extra)]
        for name, extra in order:
            tag = f"{name}-full{r+1}"
            print(f"\n=== full-confirm {tag} extra={extra!r} ===", flush=True)
            logpath, load_s = start(extra, tag)
            rates = decode_bench(tag, runs=decode_runs)
            dec[name].extend(rates)
            toks, tps, wall = prefill_bench(tag, logpath)
            pf[name].append(tps)
            print(f"[{tag}] vram={vram()}", flush=True)
    for k in dec:
        print(f"FULL-CONFIRM {k}: decode={[round(x,2) for x in dec[k]]} mean={sum(dec[k])/len(dec[k]):.2f} prefill={[round(x,1) for x in pf[k] if x]} pf_mean={sum(pf[k])/len(pf[k]):.1f}", flush=True)
    return dec, pf

def build_confirm_pair(rounds=2, decode_runs=3):
    """Interleaved build test: b12966 starter vs b13171 variant starter (both dio)."""
    global STARTER
    cfgs = [("b12966", os.path.expanduser("~/.apps/llama.cpp/start-qwen4.sh")),
            ("b13171", os.environ.get("QWEN4_STARTER_VARIANT", "/tmp/start-b13171.sh"))]
    dec = {"b12966": [], "b13171": []}
    pf = {"b12966": [], "b13171": []}
    orig = STARTER
    try:
        for r in range(rounds):
            order = cfgs if r % 2 == 0 else list(reversed(cfgs))
            for name, starter in order:
                STARTER = starter
                tag = f"{name}-build{r+1}"
                print(f"\n=== build-confirm {tag} starter={starter} ===", flush=True)
                logpath, load_s = start("", tag)
                print(f"[{tag}] up in {load_s:.0f}s vram={vram()}", flush=True)
                rates = decode_bench(tag, runs=decode_runs)
                dec[name].extend(rates)
                toks, tps, wall = prefill_bench(tag, logpath)
                pf[name].append(tps)
                print(f"[{tag}] vram={vram()}", flush=True)
    finally:
        STARTER = orig
    for k in dec:
        print(f"BUILD-CONFIRM {k}: decode={[round(x,2) for x in dec[k]]} mean={sum(dec[k])/len(dec[k]):.2f} prefill={[round(x,1) for x in pf[k] if x]} pf_mean={sum(pf[k])/len(pf[k]):.1f}", flush=True)
    return dec, pf

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "screen1"
    if mode == "screen1":
        bench_config("base", "")
        bench_config("share100", "--moe-cache-cpu-share 1.0")
        bench_config("poll0", "--poll 0")
        bench_config("poll100", "--poll 100")
    elif mode == "screen2":
        bench_config("base2", "")
        bench_config("batch8192", "--batch-size 8192")
        bench_config("cram8192", "--cache-ram 8192")
    elif mode == "build13171":
        build_confirm_pair(rounds=2, decode_runs=3)
    elif mode == "screen3":
        screen3()
    elif mode == "confirm_dio":
        confirm_full_pair("base", "", "dio", "--load-mode dio", rounds=2, decode_runs=3)
    elif mode == "confirm_poll0":
        confirm_pair("base", "", "poll0", "--poll 0", rounds=2, decode_runs=3)
    elif mode == "confirm_prefill":
        confirm_prefill_pair("base", "", "batch8192", "--batch-size 8192", rounds=2)
        confirm_prefill_pair("base", "", "poll0", "--poll 0", rounds=2)
    elif mode == "reuse":
        for name, extra in [("reuse0", ""), ("reuse256", "--cache-reuse 256")]:
            print(f"\n=== {name} extra={extra!r} ===", flush=True)
            logpath, load_s = start(extra, name)
            print(f"[{name}] up in {load_s:.0f}s vram={vram()}", flush=True)
            tail_edit_test(name, logpath)
    kill_servers()
    print("\nservers stopped; port free:", port_free(), "vram:", vram(), flush=True)
