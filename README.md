# Qwen4-35B-A3B on an 8 GB laptop GPU: 61-63 tok/s decode, ~1,160 tok/s prefill, 131k context

**A fully A/B-tested llama.cpp setup for running Qwen4-35B-A3B (Q4_K_M) on an
RTX 4060 Laptop with 8 GB of VRAM** — plus the complete research log of every
flag that was tried, measured interleaved, and kept or rejected on evidence.
No speculative-decoding tricks, no quality loss: same weights, same q8_0 KV,
same sampling. The wins are I/O path, scheduling, and cache sizing.

| | Naive-ish start | This repo (final) |
|---|---|---|
| Decode (short ctx, temp 0 code bench) | ~46.6 tok/s (old Q4_K_M stack) | **60.2 tok/s** (GSQ IQ2_S + MTP drafting) |
| Prefill (14.8k-token prompt) | ~500 tok/s | **895–1,219 tok/s** (2.75 bpw experts) |
| Decode at ~60k context depth | ~28–29 tok/s | **49.1 tok/s** |
| Context | — | **131,072** tokens, q8_0 KV |
| VRAM spare at 131k | — | ~282 MiB (MTP drafting tax; 834 MiB without) |
| Quality spot-check | — | needle recall **5/5 @ 41.5k tokens** |

## Hardware & model

- GPU: NVIDIA **RTX 4060 Laptop GPU, 8 GB** (Ada, SM89, driver 620.73.04)
- CPU: Intel i7-13650HX (6P+8E cores), 24 GB RAM, NVMe
- Model: SC117 GSQ-RCO **IQ2_S abliterated** GGUF (13.39 GB shard + shared 11.52 GB n-gram table; arch `qwen4exp`, 41 blocks: 10 full
  attention + 30 recurrent/SSM layers, 256 experts / 8 active per token,
  a 20.5B-parameter per-layer token embedding table that must live in host
  RAM on an 8 GB card). Numbers below were measured on the obliterated
  variant; the flags are model-file agnostic within this architecture.
- Engine: llama.cpp **b13171** (ggml-org nightly, CUDA 12.8), SHA-256 pinned
  below. The build choice itself was A/B-tested (decode wash vs b12966,
  prefill +3%, **+318 MiB VRAM headroom**, tested under dio load-mode).

## The configuration (copy-paste starter)

`./start-qwen4.sh` in this repo is the exact config (paths are env-configurable).
The load-bearing flags, and why each is there:

```bash
--ctx-size 131072 --cache-type-k q8_0 --cache-type-v q8_0
--threads 6 --threads-batch 12 -C 0xfff        # P-cores only; E-cores were ~8% slower
--batch-size 4096 --ubatch-size 1024           # prefill ~772 vs ~500 tok/s at ubatch 512
--parallel 1                                    # ctx is per-slot; don't halve it
--cache-ram 4096                               # revisiting a ~37k prompt: 4 tokens
                                               # reprocessed (~1s) instead of 37,092 (~50s)
--load-mode dio --lazy-mode on                  # best-of-best adopted Dec 15: +7-13% decode, +21% prefill interleaved (RAM cost accepted)
-ot per_layer_token_embd=CPU                   # 8.2 GiB PLE table stays in RAM
--n-gpu-layers 99 --n-cpu-moe 40               # all MoE experts stream from host
--moe-cache-mib 2048 --moe-cache-cpu-share 0.95
                                               # hot-expert VRAM cache (2048 leaves room for MTP draft)
--flash-attn on --fit off
--spec-type draft-mtp --spec-draft-n-max 3     # in-file MTP head: +33% decode (acceptance 56-89%)
--temp 0.7 --top-p 0.95 --top-k 0 --min-p 0.08 # canonical sampling lives server-side
--jinja --reasoning-format auto
```

Two results surprised even us:

1. **`--load-mode dio` measured faster but was reverted on RAM grounds**
   (prefill 856 vs 736 tok/s, decode 53.47 vs 51.22, interleaved AB/BA).
   Dio reads ~19 GiB eagerly at startup, leaving ~1 GiB RAM available vs
   ~20 GiB under mmap+lazy gradual fault-in. The absolute deltas (0.4s per
   512-token reply, ~3s per 15k prompt) were judged too small for the RAM
   footprint — the fastest config on one axis can be wrong overall.
2. **`--cache-ram` is a latency superpower for agent workflows.** Because
   the RAM prompt cache retains earlier conversations, re-asking a 37k-token
   prompt after two other 37k prompts costs **4 processed tokens** instead
   of 37,092. llama.cpp's default is 8192 MiB; 4096 was the measured balance
   against model page-cache pressure.

## Quickstart

```bash
# 1. Engine (pinned build, verify the checksum before trusting a nightly):
mkdir -p ~/.apps/llama-b13171
curl -fsSL -o /tmp/llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz
echo "cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742  /tmp/llama.tar.gz" | sha256sum -c -
tar -xzf /tmp/llama.tar.gz -C ~/.apps --strip-components=1 --wildcards 'llama-b13171/*' # or extract as-is
# …then either use the cudart tarball's lib dir via CUDA_LIB_DIR=…, or a pip CUDA venv:
#   pip install nvidia-cuda-runtime nvidia-cublas-cu12   # starter auto-discovers ~/.apps/cuda-env

# 2. Model: any Q4_K_M GGUF of Qwen4-35B-A3B, then:
export QWEN4_MODEL=/path/to/Qwen4-35B-A3B-Q4_K_M.gguf

# 3. Run (auto-generates a local API key at ~/.apps/llama.cpp/.api-key):
./start-qwen4.sh

# 4. Bench (temp 0, code prompt, 512 tokens):
python3 scripts/bench_local.py --model qwen4-gsq-abliterated --prompt code --temperature 0 --repeat 3
```

The server is OpenAI-compatible at `http://127.0.0.1:8080/v1` (key required).
It is designed to sit behind Pi / OpenCode-style coding agents: sampling is
canonical on the server, tool calling works (`--jinja`,
`--reasoning-format auto`), and `--cache-ram` makes long agent sessions with
repeated large contexts dramatically cheaper to resume.


## Pi Desktop (GUI daily driver)

Pi Desktop (FaqFirebase/pi-desktop, v0.2.4-alpha AppImage) is the intended
front-end. Three scripts wire it to the server; copy/adapt `scripts/pi-desktop-*`
in this repo:

- **`pi-desktop-launch`** (the desktop-entry / `pi-desktop` command): preloads the
  server detached if down, runs the GUI as a child, and **unloads the server on GUI
  exit** — but only if Pi Desktop started it (ownership marker
  `$XDG_RUNTIME_DIR/pi-desktop-qwen/server.pid`, verified against `/proc/<pid>/comm` +
  model cmdline). A server you started yourself (`pi-qwen4`) is left running.
  Second launches defer to the running instance.
- **`pi-desktop-engine`** (GUI's `piExecutablePath`): ensures the server is up
  (starts it detached if needed, records the marker), then execs stock Pi with the
  GUI's args (`--mode rpc`, …). Discovery calls (`--version`, `--list-models`) skip
  the server check. This is the reliable auto-start path; preload is best-effort.
- **`pi-qwen4`** (terminal): same ensure-up logic, then Pi CLI pinned to
  `llama-cpp/qwen4-gsq-abliterated`. `pi-qwen4 --unload` stops the server.

Pi provider config (`~/.pi/agent/models.json`): `llama-cpp/qwen4-gsq-abliterated`,
131,072 context, API key via `!cat ~/.apps/llama.cpp/.api-key` (same file the
server reads — keys can't drift). Wire-up gotchas, both hit in practice:

1. **Persisted engine path resets.** `~/.config/pi-desktop/settings.json` ships with
   `"piExecutablePath": "pi"`; a GUI edit that doesn't save leaves the wrapper
   bypassed entirely (bare `pi` isn't even on the default GUI PATH). Set the JSON
   directly (back it up first) and verify it stuck.
2. **Symlink the launcher, not the AppImage.** `~/.local/bin/pi-desktop` must point
   at `pi-desktop-launch`, or you lose preload/unload. The launcher child-waits the
   GUI — `exec`ing the AppImage forfeits the unload hook.

Caveat: `minimizeToTrayOnClose: true` means closing the window doesn't quit —
the server correctly stays up until tray-quit. No idle background servers by
design: the server lives only inside a Pi Desktop session (or an explicit
`pi-qwen4` session) and dies with it.

## Rejected, with receipts

Every candidate below was measured with the harness in `scripts/ab_bench.py`
(warmup discarded, temp-0 code bench + 20k-token prefill from the server log).
Winners had to survive **interleaved AB/BA confirmation** — sequential screens
flatter later configs by ~10% on prefill (the first cold prefill of a session
runs ~670 tok/s even for the base config), which burned us twice before we
made interleaving mandatory.

| Candidate | Result | Verdict |
|---|---|---|
| `--load-mode mmap` (baseline I/O) | decode 51.22, prefill 736 | kept (see dio row) |
| `--load-mode dio` | decode 53.47, prefill 856 (interleaved) | measured win, reverted by user decision: fills ~20 GB RAM at startup (available ~1 GiB) for +2.25 tok/s decode / +120 tok/s prefill |
| Vulkan backend | 1.26 tok/s decode | reject |
| Betelgeuse 0.10.0 engine (SM86-on-SM89) | decode 28–31 vs 52.7 | reject: needs 12 GB VRAM + official-weight drafter |
| Strata + GSQ-RCO IQ3_S (video claim: 123 peak / ~95 avg tok/s) | not run here: needs stock-weights quant switch (~28 GB) | research only — see RESEARCH.md, Dec 12 Strata section |
| Strata 0.1.79 + SC117 abliterated Compact (full test Dec 13) | decode 47.8 vs 48.9; prefill ~820 est. vs 742; needle 5/5 both; spare 552 vs 834 MiB | reject: no decode win, quant step-down vs Q4_K_M; stack deleted |
| `--no-op-offload` | prefill −59% | reject |
| `--moe-cache-mib auto` | decode −20% | reject |
| `--moe-cache-mib 2944` (vs 2816) | decode 48.3, spare 445 MiB | reject |
| `--moe-cache-cpu-share 0.5 / 1.0` | −11% / −18% decode | keep 0.95 |
| `--poll 0` / `--poll 100` | confirm: wash (decode edge was one outlier) | reject |
| `--batch-size 8192` | prefill confirm +0.4% | keep 4096 |
| `--cache-ram 8192` | decode neutral | keep 4096 |
| `--cache-reuse 256` | identical reprocessed tokens on mid-prompt insert | reject |
| `--checkpoint-min-step 0`, 64 checkpoints | no effect (default rewind already ~1k tokens) | reject |
| threads 5/12, all-core masks, `--cpu-strict`, `--prio 2` | −3% to −8% or neutral | P-cores only |
| ubatch 1536 / 2048 | worse decode, VRAM balloon | keep 1024 |
| f16 KV | decode −10% | reject |
| RAM KV (`--no-kv-offload`) | 6 tok/s | reject |
| ngram speculative | −5% on code | reject |
| DFlash2 draft | acceptance 0.27–0.37 (target mismatch), no gain | reject |
| MTP draft | impossible: this GGUF has zero NextN tensors | n/a |
| ctx > 262144 | graph-reserve OOM / crippled | stay at 131072 |

Optional **headroom profiles** (q5_1 KV: speed-neutral, +~500 MiB spare,
needle 5/5; q4_0 KV: measured, needle 5/5) are documented in
[docs/PROFILES.md](docs/PROFILES.md) — deliberate tradeoffs, not defaults.

## Method notes (steal these)

- **Interleave or lie.** Run-to-run drift here is ±5% (page cache, GPU
  clocks). AB/BA order across two rounds, warmup discarded, median-of-runs
  thinking. A single sequential screen "found" three fake +10% prefill wins.
- **Kill servers by comm name**, never `pkill -f` with a path pattern (it
  can match your own shell), and assert the port is free before each run —
  a stale variant server once produced a fake 24.8 tok/s reading.
- **Verify downloads by size *and* SHA-256.** HTTP resumed/partial files
  have fooled us before.
- Greedy (temp 0) outputs vary run-to-run even for the same config (GPU
  reduction nondeterminism). Don't diff builds by exact text; diff by
  timings, VRAM, and needle recall.
- Full dated log: [docs/RESEARCH.md](docs/RESEARCH.md).

## Caveats

- VRAM spare at 131k is ~790–820 MiB. A heavy co-resident GPU app (game,
  emulator) can still OOM the server; the launcher restarts it cleanly.
  If that matters more than the last KV precision, see the q5_1 profile.
- Decode slows with depth (53.5 tok/s short-ctx → 46.7 @ ~60k). Long
  sessions are prefill/cache-latency games — which is why `--cache-ram`
  matters more than raw decode for agent use.
- Startup is ~2s with mmap+lazy and RAM stays light (~18 GiB available after launch) because untouched expert pages never enter RAM. Dio would fill it — see the rejected table.
- The pinned engine is a nightly. It is checksum-verified and was
  smoke-tested for chat + tool calling, but pin your own build the same way.

## Files

- `start-qwen4.sh` — the adopted launcher (env-configurable paths)
- `scripts/bench_local.py` — decode bench (temp-0 code prompt)
- `scripts/ab_bench.py` — the interleaved A/B harness used for every number here
- `docs/RESEARCH.md` — complete dated research log (Dec 6 → Dec 12)
- `docs/PROFILES.md` — optional headroom/context profiles with measurements

MIT licensed. Built by vibecoding an inference engine, one interleaved
benchmark at a time.
