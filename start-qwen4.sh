#!/bin/bash
# Qwen4-35B-A3B Q4_K_M on llama.cpp — tuned for RTX 4060 Laptop 8GB (SM89).
#
# Measured on the author's rig (i7-13650HX 6P+8E, 24GB RAM, NVMe), Dec 2026:
#   short-context decode ~50.4 tok/s, prefill ~680-770 tok/s,
#   decode @60k depth 36.2 tok/s, needle recall 5/5 @41.5k tokens (q8_0),
#   VRAM spare ~836 MiB at 131072 context. Every flag below was A/B-tested
#   interleaved (warmup discarded) against the previous config — see
#   docs/RESEARCH.md for the full log including rejected candidates.
#
# Lossless wins in this file relative to a naive llama.cpp launch:
#   --load-mode mmap+lazy    gradual fault-in keeps RAM light (dio measured faster, reverted — see RESEARCH)
#   llama.cpp b13171         pinned nightly, SHA-256 verified (see README)
#   --batch-size 4096        prefill/decode up vs 2048 default-ish
#   --ubatch-size 1024       prefill ~772 vs ~500 tok/s at 512
#   --moe-cache-mib 2816     hot-expert VRAM cache: +9% decode vs 2048
#   --cache-ram 4096         revisiting an earlier ~37k prompt: 4 tokens
#                            reprocessed instead of 37,092 (50s -> ~1s)
#   -C 0xfff, threads 6/12   P-cores only (E-cores measured slower here)
#   -ot per_layer_token_embd=CPU + --n-cpu-moe 40
#                            the 20.5B-token PLE table and all MoE experts
#                            stay in host RAM; everything else on GPU
#
# Canonical sampling lives HERE (--temp/--top-p/--min-p). Clients should not
# set samplingParams, or the server defaults and client params will fight.
# --parallel 1 is intentional: ctx-size is per-slot, so more slots would
# halve per-slot context (or double KV VRAM).
#
# Env knobs:
#   LLAMA_SERVER_BIN   path to llama-server (default ~/​.apps/llama-b13171/…)
#   QWEN4_MODEL        GGUF path
#   QWEN4_API_KEY_FILE local API key file (auto-generated, 0600)
#   QWEN4_HOST/QWEN4_PORT, CUDA_LIB_DIR  (see below)
#   QWEN4_EXTRA        extra flags appended last (tuning / profiles)
set -euo pipefail

SERVER_BIN="${LLAMA_SERVER_BIN:-$HOME/.apps/llama-b13171/llama-server}"
MODEL="${QWEN4_MODEL:-$HOME/.models/llms/qwen4-obliterated/Qwen4-35B-A3B-OBLITERATED-Q4_K_M.gguf}"
API_KEY_FILE="${QWEN4_API_KEY_FILE:-$HOME/.apps/llama.cpp/.api-key}"
HOST="${QWEN4_HOST:-127.0.0.1}"
PORT="${QWEN4_PORT:-8080}"

[[ -x "$SERVER_BIN" ]] || { echo "llama-server not found/executable: $SERVER_BIN" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }

# CUDA runtime libs. The non-cudart release tarball needs libcudart/libcublas
# from somewhere: point CUDA_LIB_DIR at a cudart tarball's lib dir, or let us
# discover a pip-cuda venv (author's setup: ~/.apps/cuda-env from
# `pip install nvidia-cuda-runtime nvidia-cublas-cu12`).
CUDA_LIB_PATHS=""
if [[ -n "${CUDA_LIB_DIR:-}" ]]; then
  CUDA_LIB_PATHS="${CUDA_LIB_DIR}:"
else
  for d in "$HOME"/.apps/cuda-env/lib/python*/site-packages/nvidia; do
    [[ -d "$d/cuda_runtime/lib" ]] || continue
    CUDA_LIB_PATHS="${d}/cuda_runtime/lib:${d}/cublas/lib:${CUDA_LIB_PATHS}"
  done
fi
if [[ -n "$CUDA_LIB_PATHS" ]]; then
  export LD_LIBRARY_PATH="${CUDA_LIB_PATHS}${LD_LIBRARY_PATH:-}"
fi

# VRAM preflight: this config needs ~7.1GB. If a game/emulator is holding
# VRAM, llama.cpp otherwise dies with a cryptic CUDA OOM during load.
if command -v nvidia-smi >/dev/null 2>&1; then
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [[ "$free_mib" =~ ^[0-9]+$ ]] && [[ "$free_mib" -lt 7200 ]]; then
    echo "WARNING: only ${free_mib}MiB VRAM free; full config needs ~7.1GB and may OOM." >&2
    echo "Close GPU apps (games/emulators), or start smaller, e.g. QWEN4_EXTRA='--ctx-size 65536 --moe-cache-mib 1024'." >&2
  fi
fi

# Local API key (auto-generated once, 0600). Clients read the same file
# (e.g. Pi: "apiKey": "!cat ~/.apps/llama.cpp/.api-key") so keys never drift.
if [[ ! -f "$API_KEY_FILE" ]]; then
  mkdir -p "$(dirname "$API_KEY_FILE")"
  (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > "$API_KEY_FILE")
  echo "generated local API key: $API_KEY_FILE" >&2
fi
chmod 600 "$API_KEY_FILE" 2>/dev/null || true

exec "$SERVER_BIN" \
  --model "$MODEL" \
  --alias qwen4-obliterated \
  --host "$HOST" \
  --port "$PORT" \
  --api-key-file "$API_KEY_FILE" \
  --cors-origins localhost \
  --ctx-size 131072 \
  --cache-type-k q8_0 \
  --cache-type-v q8_0 \
  --threads 6 \
  --threads-batch 12 \
  --batch-size 4096 \
  --ubatch-size 1024 \
  -C 0xfff \
  --parallel 1 \
  --cache-ram 4096 \
  --load-mode mmap \
  --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --n-gpu-layers 99 \
  --n-cpu-moe 40 \
  --moe-cache-mib 2816 \
  --moe-cache-cpu-share 0.95 \
  --flash-attn on \
  --fit off \
  --temp 0.7 \
  --top-p 0.95 \
  --top-k 0 \
  --min-p 0.08 \
  --jinja \
  --reasoning-format auto \
  ${QWEN4_EXTRA:-}
