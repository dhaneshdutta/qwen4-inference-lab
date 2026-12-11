# Optional profiles (not the default)

The default in `start-qwen4.sh` is the quality-preserving config: q8_0 KV,
131072 context. The profiles below trade something for headroom or context.
All numbers were measured on the author's rig (RTX 4060 Laptop 8GB); see
`RESEARCH.md` for the rounds that produced them. Enable via `QWEN4_EXTRA`
(flags are appended last, so they override the starter defaults):

```bash
QWEN4_EXTRA="..." ./start-qwen4.sh
```

## Headroom profile: q5_1 KV (measured, speed-neutral)

```bash
QWEN4_EXTRA="--cache-type-k q5_1 --cache-type-v q5_1" ./start-qwen4.sh
```

- Decode 51.26 tok/s and prefill 753 tok/s in the Dec-12 screen — neutral vs
  q8_0, but VRAM spare rises to ~1017–1173 MiB (vs ~517–549 for q8_0 at the
  time), because 131k of KV is much smaller.
- Needle recall 5/5 at 13.9k tokens.
- This is still a KV-precision tradeoff (q5_1 < q8_0). It is **not** the
  default; use it if you run the model alongside other GPU apps and prefer
  not to OOM over the last drop of KV precision.

## Maximum headroom: q4_0 KV (measured Dec 10)

```bash
QWEN4_EXTRA="--cache-type-k q4_0 --cache-type-v q4_0 --moe-cache-mib 3072" ./start-qwen4.sh
```

- Decode 49.1/50.5 tok/s, VRAM spare 1062 MiB; needle recall 5/5 at both
  6.5k and 42.6k tokens (same as q8_0 on those probes).
- On the Dec-10 config, q8_0 + MoE-cache 2816 matched this speed, so there
  was no reason to spend precision. Revisit only if you specifically need
  the spare VRAM.

## 262144 context (works, fragile — not adopted)

262144 with q8_0 needs `--moe-cache-mib 1024 --ubatch-size 512` and leaves
~440 MiB spare; above 262144 the graph reserve fails/OOMs at q8_0, and
524288 only "works" at q4_0 with MoE-cache 0 (slower). The author stays at
131072: deeper context also slows decode (46.7 tok/s @60k even when tuned).

## Smaller/context-light start (when VRAM is busy)

```bash
QWEN4_EXTRA="--ctx-size 65536 --moe-cache-mib 1024" ./start-qwen4.sh
```

Useful on a machine where a game/emulator is holding a couple of GB.
