# qwen4-35b-a3b on an 8 gb laptop gpu

working notes for running qwen4-35b-a3b (sc117 gsq-rco iq2_s abliterated,
13.39 gb shard + shared 11.52 gb n-gram table) on an rtx 4060 laptop (8 gb,
sm89) behind pi / pi desktop. every number below was measured on this
machine with warmup runs discarded and interleaved ab/ba confirmation.
the dated log with raw rounds is in docs/research.md; this page is the
summary someone else can reproduce.

## results

| workload | measured | notes |
|---|---|---|
| decode, short context (temp 0 code bench) | 61-63 tok/s | mtp drafting on, acceptance 56-89% |
| prefill, 14.8k-token prompt | 895-1,219 tok/s | 2.75 bpw experts; first-run variance is large |
| decode at ~60k depth | 49.1 tok/s | engine timing, same session |
| context | 131,072 tokens | q8_0 kv, single slot |
| vram spare at 131k | ~282-442 mib | mtp drafting tax; ~834 mib with drafting off |
| needle recall @ 41.5k tokens | 5/5 | same probe that passed on the previous q4_k_m stack |

baseline this replaced: q4_k_m obliterated, 50.4 tok/s decode / 742 tok/s
prefill / no drafting possible (file had no nextn tensors). the gsq switch
bought decode and prefill at a quality cost: iq2_s is 2.75 bpw and ista
measures 95.3% of bf16 task average for it, vs 100.2% for iq3_xxs (3.25 bpw).
several numbers here trade that 5% for speed; where that matters, iq3_xxs
is the swap (same table, +2.15 gb shard).

## hardware and stack

- gpu: nvidia rtx 4060 laptop, 8 gb (ada, sm89, driver 620.73.04)
- cpu: intel i7-13650hx (6p+8e), 24 gb ram, nvme
- model: sc117/qwen4-35b-a3b-abliterated-gsq-rco-gguf, iq2_s shard
  (13,386,391,840 bytes) + n-gram table iq4_nl (11,520,258,272 bytes),
  symlinked as shard 2/2. arch qwen4exp: 40 trunk blocks (10 full-attention
  + 30 gated-deltanet), 256 routed experts / top-8, plus an in-file mtp
  block (blk.40, ~0.49 gb) used for drafting.
- engine: llama.cpp b13171 (ggml-org nightly, cuda 12.8 ubuntu x64).
  tarball sha256 cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742.
  cudart tarball sha256 ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699.
  the build was a/b-tested against b12966 (decode wash, prefill +3%,
  +318 mib vram headroom) and smoke-tested for chat + tool calling.

## configuration

start-qwen4.sh in this repo is the exact launcher (paths via env vars).
load-bearing flags, with the measurement behind each:

```bash
--ctx-size 229376 --cache-type-k q4_0 --cache-type-v q4_0
--threads 6 --threads-batch 12 -C 0xfff        # p-cores only; e-cores measured ~8% slower
--batch-size 4096 --ubatch-size 512            # 229k ctx gpu-kv at 7572mib; prefill ~890 tok/s (146k probe). 524k cpu-kv measured dec 19: decode 7.4 tok/s — rejected
--parallel 1                                    # ctx is per-slot; more slots halve it
--cache-ram 4096                               # re-asking a ~37k prompt after two others: 4 tokens reprocessed (~1 s) vs 37,092 (~50 s)
--load-mode dio --lazy-mode on                  # interleaved: +7-13% decode, +21% prefill vs mmap; ~11 gb more ram resident
-ot per_layer_token_embd=CPU                   # ple/n-gram table stays on host
--n-gpu-layers 99 --n-cpu-moe 40               # routed experts stream from host ram
--moe-cache-mib 2048 --moe-cache-cpu-share 0.95
                                               # 2048 is the max that leaves room for the mtp draft buffers; 2816 + drafting ooms at startup
--flash-attn on --fit off
--spec-type draft-mtp --spec-draft-n-max 3     # acceptance 56-89%, mean accepted len ~3; +33% decode vs no drafting at equal cache
--temp 0.7 --top-p 0.95 --top-k 0 --min-p 0.08 # sampling canonical server-side; clients should not override
--jinja --reasoning-format auto
```

two observations worth keeping:

- cache-ram is a latency feature, not a decode feature. the win is on
  revisiting earlier prompts in long agent sessions (4 tokens vs 37,092
  reprocessed in the probe above). llama.cpp defaults to 8192 mib; 4096 was
  the measured balance against page-cache pressure on the old stack.
- dio's advantage is real but small and was rejected twice on ram grounds
  before being adopted on speed-first priority (dec 15). at 13.4 gb file
  size the ram cost is ~11 gb resident vs ~17 gb free under mmap, and the
  interleaved decode delta is +3% to +13% depending on the run pair. it is
  a tradeoff decision, documented as such in the log, not a free win.

## quickstart

```bash
# 1. engine (pinned nightly; verify before trusting):
mkdir -p ~/.apps/llama-b13171
curl -fsSL -o /tmp/llama.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13171/llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz
echo "cf3216ad10c759152cefae78fd99ed06c3463a0fbe0ca90d03acf237cf666742  /tmp/llama.tar.gz" | sha256sum -c -
tar -xzf /tmp/llama.tar.gz -C ~/.apps
# cudart libs for the non-cudart tarball (or point cuda_lib_dir at a cudart dir):
curl -fsSL -o /tmp/cudart.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b13171/cudart-llama-b13171-bin-ubuntu-cuda-12.8-x64.tar.gz
echo "ae71fc04fd352174d58f64280ffec8fef0b082e78abab54cf32b711581878699  /tmp/cudart.tar.gz" | sha256sum -c -
mkdir -p ~/.apps/cudart-b13171 && tar -xzf /tmp/cudart.tar.gz -C ~/.apps/cudart-b13171 --strip-components=1

# 2. model: sc117 iq2_s shard + a shared n-gram table (iq4_nl, 11.52 gb),
#    table symlinked as shard 2/2 next to the shard. then:
export QWEN4_MODEL=/path/to/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf

# 3. run (generates a local api key at ~/.apps/llama.cpp/.api-key, mode 600):
./start-qwen4.sh

# 4. bench (temp 0, code prompt, 512 tokens):
python3 scripts/bench_local.py --model qwen4-gsq-abliterated --prompt code --temperature 0 --repeat 3
```

the endpoint is openai-compatible at http://127.0.0.1:8080/v1 (api key
required). tool calling works through --jinja / --reasoning-format auto.

## pi desktop

pi desktop (faqfirebase/pi-desktop, v0.2.4-alpha appimage) is the gui used
day to day. three scripts in scripts/ wire it to the server:

- pi-desktop-launch is the desktop entry point. it preloads the server if
  down, runs the gui as a child, and unloads the server when the gui exits,
  but only if it started it (ownership marker in
  $xdg_runtime_dir/pi-desktop-qwen/server.pid, checked against the pid's
  comm and cmdline). a server started by hand stays up. a second launch
  defers to the running instance.
- pi-desktop-engine is the gui's pi executable. it ensures the server is up
  (starting it detached and recording the marker if needed), then execs pi
  with the gui's arguments. discovery calls (--version, --list-models) skip
  the server check. this spawn path is the reliable auto-start; the
  launcher's preload is best-effort.
- pi-qwen4 is the terminal equivalent: ensure server, then pi cli pinned to
  llama-cpp/qwen4-gsq-abliterated. pi-qwen4 --unload stops the server.

provider config lives in ~/.pi/agent/models.json: llama-cpp/qwen4-gsq-abliterated,
131072 context, api key read from the same file the server uses (!cat), so
client and server keys cannot drift.

two wiring faults recur and are worth checking first when the gui does not
auto-start:

1. the persisted engine path. ~/.config/pi-desktop/settings.json defaults to
   "piexecutablepath": "pi"; a gui edit that does not save leaves the wrapper
   bypassed (bare pi is not on the default gui path). set the json directly,
   backing it up first, and re-read it to confirm.
2. the pi-desktop symlink. it must point at pi-desktop-launch, not the
   appimage. exec-ing the appimage forfeits the unload hook because nothing
   waits on the gui process.

note: with minimize-to-tray enabled, closing the window does not quit, and
the server correctly stays up until tray-quit. there are no idle background
servers by design; the server exists only inside a pi desktop session or an
explicit pi-qwen4 session.

## rejected candidates

each row was measured with scripts/bench_local.py or scripts/ab_bench.py
(temp 0 code bench + 20k-token prefill from the server log, warmup discarded).
adoptions required interleaved ab/ba confirmation; sequential screens
systematically flattered later configs by ~10% on prefill, which produced
three fake wins before interleaving became mandatory.

| candidate | measured result | verdict |
|---|---|---|
| mmap load-mode (vs dio) | decode 64.2 / prefill 1,059 (interleaved, gsq file) | not adopted after dec 15 priority change; dio kept |
| dio load-mode (q4_k_m stack, dec 12) | decode 53.47 vs 51.22, prefill 856 vs 736 | rejected then on ram grounds; re-adopted dec 15 on gsq stack |
| moe-cache 2816 + mtp drafting | oom at startup (315 mib draft compute buffer) | hard cap; 2048 is the max with drafting |
| --no-op-offload | prefill -59% | reject |
| --moe-cache-mib auto | decode -20% | reject |
| --moe-cache-cpu-share 0.5 / 1.0 | decode -11% / -18% | keep 0.95 |
| --poll 0 / 100 | confirmation wash (screen edge was one outlier) | reject |
| --batch-size 8192 | prefill +0.4% interleaved | keep 4096 |
| --cache-ram 8192 | decode neutral | keep 4096 |
| --cache-reuse 256 | identical reprocessed tokens on mid-prompt insert | reject |
| checkpoint-min-step 0 (64 checkpoints) | no effect; default rewind already ~1k tokens | reject |
| threads 5/12, all-core masks, cpu-strict, prio 2 | -3% to -8% or neutral | p-cores only |
| ubatch 1536 / 2048 | worse decode, vram balloon | keep 1024 |
| f16 kv | decode -10% | reject |
| q5_1 / q4_0 kv (vs q8_0) | speed-neutral to faster, needle 5/5 | not adopted by default: precision tradeoff; see docs/profiles.md |
| ram kv (--no-kv-offload) | 6 tok/s | reject |
| ngram speculative | -5% on code | reject |
| dflash2 draft (external) | acceptance 0.27-0.37 (target mismatch) | reject |
| vulkan backend | 1.26 tok/s decode | reject |
| betelgeuse 0.10.0 (sm86 on sm89) | decode 28-31 vs 52.7 tuned | reject: needs 12 gb vram + official-weight drafter |
| strata 0.1.79 + sc117 compact (full test) | decode 47.8 vs 48.9, prefill ~820 vs 742, needle 5/5 both | reject: no decode win, quant step-down; stack deleted |
| strata + official iq3_s (video claim 123 peak / ~95 avg) | not run: needs stock quant switch (~28 gb) | research only |
| ctx 229376 q4_0 ub512 | 7572mib, needle ok @146k, prefill ~890, decode ~57-66 | adopt (dec 19 revert) |
| ctx 524288 q4_0 cpu-kv ub256 | loads 7464mib; decode 7.4 tok/s shallow, 5.1 @146k | reject: cpu kv too slow |
| ctx 1048576 | loads only all-cpu+mmap+small caches, swap-heavy, ~11 tok/s shallow | reject: impractical |
| ctx 262144 | q8 oom at load; q4 ub512 crashes on first request; q4 ub256 works but prefill ~600 | reject (speed) |

## method

- interleave or the numbers lie. drift here is +/-5% (page cache, gpu clocks).
  ab/ba order across two rounds, warmup discarded. a single sequential screen
  found three fake +10% prefill wins.
- kill servers by comm name (ps -eo pid,comm), never pkill -f with a path
  pattern: it can match your own shell. assert the port is free before each
  run; a stale variant server once produced a fake 24.8 tok/s reading.
- verify downloads by size and sha-256. resumed/partial http downloads have
  passed eyeball checks and failed hashes.
- greedy outputs vary run-to-run even for one config (gpu reduction
  nondeterminism). compare timings, vram, and needle recall, not exact text.
- full dated log: docs/research.md.

## caveats

- vram spare with drafting on is ~282-442 mib. a co-resident gpu app can oom
  the server; the launcher restarts it cleanly, but a mid-chat restart loses
  the turn. drop --spec-type draft-mtp if co-running matters more than speed.
- decode slows with depth (61-63 short-ctx, ~49 at 60k). long sessions are
  prefill- and cache-latency-bound, which is why cache-ram matters more than
  raw decode for agent use.
- startup is ~10-15 s with dio (eager read) vs ~2 s with mmap+lazy. the
  tradeoff is documented above; either mode is a one-line change.
- the engine is a pinned nightly. it is checksum-verified and smoke-tested
  for chat and tool calling; pin your own build the same way.
- iq2_s quality: see the results section. iq3_xxs is the quality-side swap.

## files

- start-qwen4.sh - adopted starter (env-configurable paths)
- scripts/bench_local.py - decode bench (temp 0 code prompt)
- scripts/ab_bench.py - interleaved a/b harness
- scripts/pi-desktop-launch - gui launcher: preload + unload on quit
- scripts/pi-desktop-engine - gui engine wrapper: ensure server, exec pi
- scripts/pi-qwen4 - terminal launcher (auto-start + --unload)
- docs/research.md - dated log, dec 6 to dec 15
- docs/profiles.md - optional headroom/context profiles with measurements

mit license. numbers and scripts are from this machine; treat hardware-
specific flags (thread masks, cache sizes) as starting points, not constants.
