# Qwen4-35B-A3B-Obliterated inference research — 2026-12-06 (+ Dec 10 round appended at end)

> NOTE: the Dec 10 autonomous round (batch 4096, cache-ram 4096, MoE-cache 2816 adopted; b13120 rejected) is appended at the end of this file under "2026-12-10 round". Filename kept for link stability.

Rig: RTX 4060 Laptop 8GB (sm89), i7-13650HX (6P+8E), 24GB RAM.
Model: ~/.models/llms/qwen4-obliterated/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf
(55.5B params incl. 20.5B PLE embedding; 41 blocks, 10 full-attention + 30 SSM,
256 experts / 8 active; native ctx 1,048,576, served 131,072, q8_0 KV).

## Adopted config (in ~/.apps/llama.cpp/start-qwen4.sh — unchanged by this research)

- llama.cpp b12966 (Unsloth CUDA12 portable, latest published Unsloth build)
- --ctx-size 131072 --parallel 1 --cache-type-k/v q8_0 --flash-attn on
- --threads 6 --threads-batch 12 -C 0xfff (P-cores only)
- --batch-size 2048 --ubatch-size 1024 (prefill ~700 tok/s vs ~500 at 512)
- --n-gpu-layers 99 --n-cpu-moe 40 -ot per_layer_token_embd=CPU
- --moe-cache-mib 2560 --moe-cache-cpu-share 0.95 (decode ~48-50 tok/s warm short-ctx)
- --load-mode mmap --lazy-mode on (34GB file > RAM; load-mode none would swap-thrash)
- sampling: temp 0.7 / top-p 0.95 / top-k 0 / min-p 0.08 (server-canonical; Pi omits samplingParams)
- API key file + --cors-origins localhost (security fix), VRAM preflight warning

Baseline decode: ~45-50 tok/s short context, ~25 tok/s at 59k depth,
prefill ~660-770 tok/s (ub1024). Run-to-run drift is +/-5% (page cache, clocks);
cold first runs read ~10% lower — always warm up + interleave A/B.

## Rejected candidates (measured this session, temp=0 code bench + 20k prefill)

| Candidate | Short decode | Prefill | Verdict |
|---|---|---|---|
| llama.cpp b13000 (ggml-org, SHA-verified) | 44.5 vs 46.5 base | ~equal 602 | Neutral — keep b12966 |
| Vulkan backend (b12966) | **1.26 tok/s** | ~12 tok/s | Catastrophic — reject |
| --no-repack | 49.4 then 46.2 on retest | neutral | Was drift noise — reject |
| --no-op-offload | 46.3 | **268 (-59%)** | Reject |
| --moe-cache-mib auto | 37.3 (-20%) | 635 | Reject (cache sized tiny) |
| --ubatch-size 1536 | 46.7 vs 48.1 base | 606 vs 722 base | Reject (+VRAM 356MiB free) |
| --threads-batch 20 -Cb 0xFFFFF | 48.4 | 685 vs 722 | Neutral/negative — reject |
| --threads 5 | 47.4 | 661 | Neutral — keep 6 |
| f16 KV (+mc1024 to fit) | 43.4 (-10%) | 651 | Reject |
| threads 12 / all-core mask | worse (-7-8%) | — | Reject (earlier session) |
| --cpu-strict 1 | -3% | — | Reject (earlier) |
| --n-cpu-moe 16..38 | neutral (moe-cache dominates) | — | Keep 40 (earlier) |
| ngram speculative | -5% | — | Reject (earlier + Dec 5 tuning) |
| draft-mtp | impossible: GGUF has zero NextN tensors | — | Dead end |
| draft-dflash2 (RadixArk, converted) | acceptance 0.27-0.37, ~46 tok/s = baseline | — | No gain: obliterated-target mismatch + CPU-MoE verify cost (see ~/.models/llms/dflash2/README.md) |
| --moe-cache-cpu-share 0.5 | -11% | — | Reject (earlier session) |

## Context ceiling (tested)

- 262144 q8 GPU KV + mc1024 + ub512: works (7416 MiB, 442 free), short 43.5,
  depth-60k decode 27.4 — but prefill drops (ub512) and headroom is fragile.
- 320k q8 / 384k q8 / 524k q4 (mc0+ub256): graph-reserve OOM at load or crippled.
- RAM KV (--no-kv-offload): decode collapses to 6 tok/s (CUDA graph breaks).
- User chose: stay at 131072.

## Method notes

- Harness: /tmp/opencode/ab_test.py, ab2.py (warmup discarded, code temp0 512tok,
  ctx_stress 20000 prefill from server log prompt-eval line).
- Quality is unchanged by adopted flags (same weights/sampling/KV); greedy outputs
  vary run-to-run even same-config (GPU reduction nondeterminism) — verified.
- Server left running detached (setsid) with adopted config at end of research.


---

## 2026-12-10 round (autonomous)

Config at start of round: b12966, ctx 131072, q8_0 KV, threads 6/12, batch 2048, ubatch 1024,
n-cpu-moe 40, MoE-cache 2560 share 0.95, cache-ram 2048, mmap+lazy.

### Adopted (confirmed, interleaved)
- **--batch-size 4096** (was 2048): decode 49.2/47.4 vs base 47.6/43.8; prefill 733/678 vs 664/578. Lossless (scheduling only).
- **--cache-ram 4096** (was 2048): prompt A re-asked after B and C at ~37k tokens each:
  reprocessed 4 tokens (0.6-1.3s) vs 37092 tokens (50.4s) at 2048. 13x latency cut on revisiting
  earlier prompts; 3072 also retained, 4096 chosen as balance. No regression on short decode
  (45.8 tok/s, 653 prefill, within drift band).
  Note: llama.cpp default cache-ram is 8192; 2048 was leaving prompt-reuse performance on the table.
- **--moe-cache-mib 2816** (was 2560): 52.66/52.74 vs interleaved base 50.18/50.61 (+4-5%), prefill
  767/756 vs 723. VRAM headroom ~511 MiB (caveat: below the 806 MiB of 2560; a small GPU spike could OOM).
  mc2688: 50.79, 641 MiB spare - not clearly better, rejected.

### Tested and rejected
- --checkpoint-min-step 0 / --ctx-checkpoints 64: rewind after a tail edit already reprocesses only
  ~1034 of 14836 tokens by default; flags changed nothing.
- --prio 2 --prio-batch 3: 49.94 vs base 50.18 - neutral.
- llama.cpp b13120 (ggml-org, CUDA 12.8, SHA-256 verified): decode 52.02/51.31 vs base 52.47/53.0;
  prefill 784 then 697 vs base 669 then 763 - prefill swing is drift; no win. Stay on b12966.
- q4_0 KV + MoE-cache 3072: 49.1/50.5 decode, 1062 MiB spare; needle recall 5/5 at both 6.5k and
  42.6k tokens (same as q8_0). Not adopted - precision tradeoff, and at MoE-cache 2816 q8_0 now
  reaches 52.7 tok/s anyway.

### Harness gotchas learned
- The starter's QWEN4_EXTRA override and pkill patterns must cover EVERY build path being tested;
  a leftover server from a variant build held :8080 and VRAM and produced a fake 24.8 tok/s reading.
- Kill stale servers by comm name (ps -eo pid,comm | awk '$2 ~ /^llama-server/'), not -f pattern,
  so the command cannot match its own shell.

## 2026-12-11 — Betelgeuse (external engine check)
Installed ~/.local/opt/betelgeuse 0.10.0 (CUDA 13). SM86 cubin runs on SM89 (binary-compatible, warnings only).
Their tuned profile (prefill-min-tokens 4096, phase ubatch, KV q4_0) adapted to 8GB (n-cpu-moe 40):
decode 28.3 tok/s, 31.4 with moe-cache 2400; prefill 20k: 278 tok/s at ubatch 2048, 645 tok/s at phase ubatch 4096.
32k ctx, 4.2-5.0GB VRAM used. Tuned llama.cpp b12966: 52.7 decode, ~660-770 prefill, 131k ctx.
Verdict: rejected on this rig (12GB VRAM + official-weight DFlash2 drafter required; obliterated model mismatch).
Left installed (886MB) for possible 12GB+ revisit; server restored to tuned llama.cpp config after test.

---

## 2026-12-12 round (autonomous)

Config at start: b12966, ctx 131072, q8_0 KV, batch 4096/ubatch 1024, MoE-cache 2816 share 0.95,
cache-ram 4096, mmap+lazy. Harness: /tmp/opencode/ab_dec12.py (kill-by-comm, port-free assert,
warmup discarded, prefill from server prompt-eval log line). System checks: CPU governor already
`performance` on all policies (intel_pstate), THP=madvise, GPU power limit already 90W — no system win.

### Adopted (confirmed, interleaved AB/BA)
- **--load-mode dio** (was mmap): decode 53.47 vs 51.22 (+4.4%, every dio run ≥ every base run bar one
  tie), prefill 856 vs 736 tok/s (+16%). Startup ~14-18s vs ~2s. VRAM spare after prefill 481 vs 517-549.
- **llama.cpp b13171** (ggml-org, CUDA 12.8 ubuntu x64 tarball, SHA-256 cf3216ad… verified) on top of dio:
  decode 53.50 vs 53.64 (wash), prefill 882 vs 856 (+3%, consistent both rounds), VRAM spare after
  prefill 799 vs 481 MiB (+318). Tool-call smoke passed (finish_reason=tool_calls, correct args).
  Final adopted: b13171 + dio + previous flags. Short-ctx decode ~53.5, prefill ~882 (14.8k-token probe).

### Tested and rejected (Dec 12)
- --moe-cache-cpu-share 1.0: decode 40.25 (-18%). Reject.
- --poll 0: decode confirm 51.47 vs 49.40 driven by one base outlier (42.68); round 2 tied (51.25 vs 51.28);
  prefill confirm 771.6 vs 772.5 (wash). Reject (no confirmed win). --poll 100 screen neutral.
- --batch-size 8192: sequential screen 764 vs 682 was an order/warm effect (cache-ram 8192, which cannot
  affect a cold prefill, also screened 763); interleaved prefill confirm 767.0 vs 763.9 (+0.4%). Reject.
- --cache-ram 8192: decode 52.30 neutral vs 51.82 base; keep 4096 (retention already adequate at 4096).
- --cache-reuse 256: mid-prompt-insert test reprocessed 10902 tokens, identical to default. Reject.
- --moe-cache-mib 2944: decode 46.65/49.95, spare 445 MiB. Reject.
- q5_1 KV: decode 51.26 (neutral), prefill 753, VRAM spare 1017-1173 (+~500 vs q8_0), needle 5/5 at 13.9k.
  Not adopted — precision tradeoff, same status as q4_0 (user decision pending); documented as optional
  headroom profile.

### Notes
- Sequential screens (one config after another) systematically flatter later configs by ~10% on prefill
  (first prefill after a cold start runs ~670-680 even for base). Always confirm prefill interleaved.
- Server left running detached on final adopted config; inference spot-checked.

---

## 2026-12-12 (later) — Strata video claim check (research only, user decision)

Source: Red Stapler, I ran Qwen 4 35B at 123 tok/s on 8GB VRAM (YouTube gujivR454ko, 4:51).
Transcript via browser transcript panel (caption endpoint returned 200/empty without a
playback token; yt-dlp hit 429/SABR). No download, no load — research only per user decision.

Claims:
- Engine: Strata (Niko1221/Strata, public, v0.2.29, Linux/Windows, auto-downloads the model
  from HF). Same GSQ-RCO pack family Betelgeuse recommends; Betelgeuse ships LICENSE.Strata
  (sibling/fork lineage).
- Quant: ISTA-DASLab GSQ-RCO IQ3_S, 3.50 bpw per-tensor mixed allocation. Shard 1 = 16.61 GB
  (GSQ repo hosts only shard 1; PLE shard ~11.5 GB comes from Unsloth UD-IQ4_XS) — ~28 GB total
  vs our Q4_K_M single 34 GB file: roughly half the bytes streamed per token.
- Speeds: ~95 tok/s average decode on coding tasks, 123 peak (the title number is the peak).
  Prefill ASR-garbled in transcript (roughly 1,000-2,000 claimed, unverified). RTX 5060 Ti 16 GB:
  ~150 avg decode, ~2,000-2,500 prefill. Claims decode holds up at very long context.
- Weights: stock Qwen4 (Strata pack), not obliterated.
- Video own caveat (The Bad chapter): high quant sensitivity; accuracy ~95% even at Q8 per the
  video; full intelligence needs unquantized BF16. Author is happy with GSQ-RCO / Unsloth 4-bit.

Comparison vs our rig (b13171+dio, Q4_K_M obliterated): 53.5 short-ctx decode mean, 882-905
prefill, 46.7 tok/s decode @60k depth, needle 5/5 @41.5k q8_0. The video gap is explained by
quant bytes/token (3.5 vs ~8 bpw effective) + Strata Qwen4-specific kernels + peak-vs-mean
reporting (123 peak vs 95 avg vs our sustained mean). Betelgeuse on our Q4_K_M got 28-31 tok/s
(wrong quant/profile for that engine family); the Strata result does not contradict it.

Verdict: claim plausible for Strata + GSQ-RCO IQ3_S on an RTX 4060, but not comparable to
Q4_K_M numbers and not a drop-in for our obliterated daily driver. Revisit only if disk is
freed (37 GB free vs ~28 GB pack) or stock-weights GSQ becomes acceptable; cleanest test then
is GSQ IQ3_S in b13171+dio (isolates quant) before Strata itself.

---

## 2026-12-12 (later) — dio reverted by user decision (RAM footprint)

Absolute deltas dio vs mmap (interleaved, same build b12966): decode 53.47 vs 51.22
(+2.25 tok/s, ~0.4s per 512-token reply); prefill 856 vs 736 (+120 tok/s, ~2.8s per
14.8k-token prompt). User judged too small vs RAM cost: dio startup touches ~19GiB
(server VmHWM 19GiB, Cached ~20GB, MemAvailable ~1.0GiB right after Pi Desktop launch
auto-started the server) vs mmap+lazy gradual fault-in (MemAvailable ~18GiB after
launch; untouched expert pages never enter RAM). Pi Desktop itself is ~220MB — the
spike was entirely the inference server load mode.

Reverted starter to mmap+lazy same day. Final mmap+b13171 measured after revert:
decode mean 50.42 (49.41/50.85/51.01, cold first run 23.51 discarded), prefill 20k
probe 676.8 tok/s first-run (736-772 in warm interleaved rounds), depth: 59.8k prompt
prefill 767.6 tok/s + decode 36.18 tok/s, VRAM spare 836 MiB, RAM available 18GiB.
Pi Desktop auto-start hardening from the same day remains (settings.json engine path
fix + launcher preload + setsid wrapper; verified via RPC spawn test and launcher
preload test, server up ~14s under dio / ~2s under mmap).

---

## 2026-12-13 — Full Strata test (SC117 abliterated Compact) — REJECTED, stack deleted

Installed: Strata Terminal 0.1.79 + engine 0.1.79 (cuda13, signed feed). Model:
SC117/Qwen4-35B-A3B-abliterated-Strata Compact (11.49 GB) + PLE-Q4 (11.52 GB) + MTP (0.38 GB);
all SHA-256 verified against the repo SHA256SUMS.txt. Launched via --model-path custom build
(131072 ctx, int8 KV, MTP drafting auto). Custom packs needed hand-derived tokenizer files
(vocab.json/merges.txt/token_type.json derived from tokenizer.json) — Strata's auto-generator
only covers Hy4/Inkling/Ling shapes.

Interleaved head-to-head vs tuned llama.cpp (same prompts, warmup discarded):
- Decode (code 512 tok): Strata 47.79 (47.71/47.82/47.83) vs llama 48.91 mean (49.6 earlier round)
- Prefill 14.8k: Strata 18.1s wall (~820 tok/s est.) vs llama 19,985 ms = 742 tok/s
- Depth 60k: llama decode 42.75 tok/s (engine timing); Strata wall 83.8s (no per-phase split logged)
- Needle @41.5k: 5/5 both. Tool calling + smoke reply correct on Strata.
- VRAM: Strata 7,306 used / 552 MiB free vs llama 7,024 / 834 MiB. RAM avail 12 GiB vs 18 GiB.
- PLE table could not lock in RAM (RLIMIT_MEMLOCK 4 GiB; Strata notes lock measured up to +6% decode).
- Video claim (123 peak / ~95 avg) did not reproduce: needs stock weights + GSQ-RCO + MTP acceptance;
  abliterated acceptance unmeasured; peak-vs-mean reporting.

Verdict: no win on this 8 GB rig, plus a quant-quality step-down (Compact ~IQ3-class vs Q4_K_M).
User decision: delete the entire Strata stack (engine, packs, terminal, state). ~22.6 GB reclaimed;
disk back to 30 GB free. llama.cpp stack untouched and left running.
Untried Strata levers (recorded for completeness): DFlash2 drafting pack + memlock raise.

---

## 2026-12-15 — from scratch: SC117 GSQ IQ2_S abliterated adopted (llama.cpp + MTP)

User deleted the entire previous stack (Q4_K_M obliterated model, engines, Pi, Pi Desktop,
sessions) and rebuilt minimal: llama.cpp b13171 (SHA-verified) + SC117 GSQ-RCO IQ2_S
abliterated (13.39 GB shard + shared 11.52 GB n-gram table) in
~/.models/llms/qwen4-gsq-abliterated/ (same layout convention as the old 34 GB file).
Pi Desktop reinstalled as AppImage v0.2.4-alpha (143 MB) — source build rejected:
identical binary, 10-20x disk/time (Electron toolchain). Pi CLI 0.73.1 via npm.

Measured (tuned starter, MTP draft-mtp n-max 3, MoE-cache 2048 for draft headroom):
- Decode: 60.2 tok/s mean (60.7/62.0/58.0), acceptance 56-89%, mean accepted len ~3
- Prefill 14.8k probe: 895 tok/s this run (1,219 in the first GSQ run — first-run variance)
- Depth 60k: prefill 1,049 tok/s, decode 49.1 tok/s
- Needle @41.5k: 5/5. VRAM spare 282 MiB (MTP tax vs 834 MiB on the old stack).

Context vs other builds measured on this card (2026-12-13/15):
- Official ISTA IQ2_S (stock) + MTP: 71.4 tok/s decode, acceptance 65-86% — stock drafts
  ~13% better than abliterated; refused behavior intact (user chose abliterated anyway)
- Old Q4_K_M obliterated: 50.4 decode / 742 prefill / no drafting possible (no NextN)
- SC117 GSQ IQ2_S no-MTP: 54.1 decode / 1,219 prefill (first run)

Quality note: IQ2_S is 2.75 bpw — ISTA measures 95.3% BF16 task-average recovery
(AIME/GPQA/LCB/TBench/DeepSWE) vs IQ3_XXS 100.2%. The speed here is bought with ~5%
quality; see docs/PROFILES.md options. No idle background servers by user rule:
server starts on demand, killed after use; Pi Desktop launcher unloads on GUI quit.

---

## 2026-12-15 (later) — dio retest on GSQ IQ2_S: rejected (interleaved); Pi Desktop wiring fix

dio vs mmap on SC117 GSQ IQ2_S abliterated (starter config, MTP n-max 3, cache 2048):
sequential screen flattered dio (+50% decode) — interleaved AB/BA (2 rounds each) collapsed it:
- decode: dio 66.0 (68.0, 64.0) vs mmap 64.2 (65.8, 62.5) — +2.8%, inside drift
- prefill 14.8k: dio 1,176 vs mmap 1,059 (+11%)
- depth-60k decode: dio 53.5 vs mmap 54.9 (worse)
- RAM available after: dio ~6.3 GiB vs mmap ~17 GiB
Verdict: reject dio again (same as Dec 12 on Q4_K_M). Starter stays mmap+lazy.

Pi Desktop wiring repairs (fresh install drift): settings.json piExecutablePath was still
"pi" (wrapper bypassed) and the pi-desktop symlink pointed at the AppImage directly.
Fixed: engine path -> ~/.local/bin/pi-desktop-engine (backup .bak-20261215),
symlink -> pi-desktop-launch. Verified: stubbed-GUI preload test + wrapper RPC spawn
(get_state success, qwen4-gsq-abliterated @131072). Preload is best-effort; wrapper
spawn is the reliable path. Server killed after tests (GPU idle by user rule).

---

## 2026-12-15 (later) — best-of-best adoption: dio re-adopted for GSQ file (user priority: speed, crash-free only constraint)

User clarified RAM/VRAM usage is irrelevant unless the server crashes mid-chat. Best-of-best
shootout (interleaved AB/BA, MTP n-max 3 throughout):
- cache 2816 + MTP: OOM at startup (315 MiB draft compute buffer) — hard-capped out
- dio+2048+MTP: decode 62.8 (bench_local) / 59.5 (opt-bench), prefill 1,159 tok/s
- mmap+2048+MTP: decode 55.6 / 60.1, prefill 956 tok/s (means of r1+r2)
- dio wins decode +7-13% and prefill +21% interleaved; depth-60k decode was a wash in the
  earlier dio AB/BA (53.5 vs 54.9) — accepted tradeoff per user priority
**Adopted: --load-mode dio (starter, cache stays 2048 for draft headroom).**
Verified: inference spot-check 'best config live', bench mean 60.8, VRAM 7,494/364 spare,
RAM available ~6.7 GiB under dio (vs ~17 mmap). Server killed after verify (no idle rule).
Note the Dec 12/15 dio rejections were RAM-cost judgments, not speed — speed verdict
flips with the user's stated priority.

Erratum (2026-12-14 maintenance): after the test above, the user ordered the llama.cpp server stopped/unloaded as well — server stopped, GPU ~2 MiB used, ~19 GiB RAM available (live-verified 2026-12-14). The Betelgeuse install was deleted on 2026-12-13 to reclaim disk before the Strata test ("left installed" notes elsewhere are superseded).


## 2026-12-17 — context push: 131072 -> 229376 (q4_0 kv, ub512)

Native ctx is 1048576 (gguf metadata, rope freq_base 1e7, no scaling needed);
the ceiling was always kv memory on 8gb. measured on this rig:

- 262144 q8_0 kv: oom during load (compute-buffer alloc fails).
- 262144 q4_0 kv ub512: loads, crashes on first request (cublas create).
- 262144 q4_0 kv ub256: works; needle (crimson-7719) correct at 146071
  prompt tokens; prefill 597 tok/s, decode ~57 tok/s at that depth.
- 204800 q4_0 kv ub1024: loads at 7600mib (faster-prefill fallback).
- 229376 q4_0 kv ub512: adopted. loads at 7572mib; same 146k needle correct;
  prefill 891 tok/s. mtp nextn device buffer falls back to host (warning only).

Pi side (live config, ~/.pi/agent): models.json contextWindow 229376;
settings.json compaction {enabled, reserveTokens 24576, keepRecentTokens
20000} for a ~204800 trigger. backups: models.json.bak-131k,
settings.json.bak-pre256k.

dec 19: raised to 262144 (q4_0 kv, ub256) per user preference for max context
over prefill speed; pi window 262144, compaction reserve 24576 (trigger
~237568). 229376+ub512 numbers above remain the faster-prefill fallback.

dec 19 (later): settled at 524288 ctx q4_0 cpu-kv ub256 (loads 7464mib,
tiny ok, survives idle). 1048576 also loads/serves with mmap + cache-ram
512 + moe-cache 512 (decode ~11 tok/s shallow, swap-heavy) but the dio
variant dies shortly after listening; 786432 fails graph-reserve (2.1gb
pp buffer) even at ub128/ngl24, 655360 needs attn-on-cpu override.
pi window 524288, compaction reserve 131072 (trigger ~393216).

dec 19 (later): 524288 cpu-kv measured and rejected by user (decode 7.4
tok/s shallow, 5.1 @146k, prefill ~390). reverted to 229376 q4_0 gpu-kv
ub512 (bench: code 512tok mean 65.8 tok/s incl reasoning; prefill 854
tok/s @20k, ~890 @146k earlier). gpu power under load measured 57-63w
@2655-2670mhz (115w ceiling via dynamic boost) — decode is cpu/moE-
streaming bound, not power bound. pi compaction triggers at window-
reserve (204800 @ reserve 24576); checks run at agent_end + pre-prompt
only, so long turns overshoot (tokensBefore 229699 seen in the wild)
before summarizing ~185k tokens (~3.5min prefill + output).
