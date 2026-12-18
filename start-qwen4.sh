#!/bin/bash
# SC117 GSQ-RCO IQ2_S abliterated Qwen4-35B-A3B — llama.cpp b13171, tuned Dec 15.
# Measured on RTX 4060 Laptop 8GB: decode ~63 tok/s (MTP draft, 59-68% acceptance),
# prefill ~1,219 tok/s (14.8k probe), depth-60k decode ~47.8 (no-MTP basis).
# Dec 17: context raised 131072 -> 229376. The model is native 1M-context
# (GGUF context_length=1048576, no rope scaling needed). Measured on this
# 8GB card: 229376+q4_0 KV+ubatch512 loads at 7572MiB, needle recall at
# 146k tokens correct, prefill ~890 tok/s. 262144 also works with q4_0 KV +
# ubatch256 (prefill ~600 tok/s) if max context beats speed; q8_0 KV OOMs
# at 256k and ubatch512 crashes there. 204800+q4_0 also loads (7600MiB).
# Dec 19: raised to 262144 (q4_0 kv, ubatch 256) for max context over
# prefill speed; 229376+ub512 measured ~890 tok/s prefill.
# Dec 19 (later): settled on 524288 ctx, q4_0 kv on CPU (--no-kv-offload),
# ubatch 256, ngl 99 + cpu-moe 40 (loads 7464mib, tiny prompt OK). 1m also
# loads/serves with mmap+small ram caches but dio variant oom-dies after
# listening and swap fills; 262144+ub256 (gpu kv) and 229376+ub512 remain
# the fast configs if max ctx ever stops mattering.
# MTP requires MoE-cache headroom for the draft context: 2048 (not 2816) — see RESEARCH.md in qwen4-inference-lab.
set -euo pipefail

SERVER_BIN=${LLAMA_SERVER_BIN:-$HOME/.apps/llama-b13171/llama-server}
MODEL=${QWEN4_MODEL:-$HOME/.models/llms/qwen4-gsq-abliterated/Qwen4-35B-A3B-GSQ-RCO-IQ2_S-abliterated-00001-of-00002.gguf}
API_KEY_FILE=${QWEN4_API_KEY_FILE:-$HOME/.apps/llama.cpp/.api-key}
HOST=${QWEN4_HOST:-127.0.0.1}
PORT=${QWEN4_PORT:-8080}

[[ -x "$SERVER_BIN" ]] || { echo "llama-server not found: $SERVER_BIN" >&2; exit 1; }
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }

CUDA_LIB_DIR="${CUDA_LIB_DIR:-$HOME/.apps/cudart-b13171}"
if [[ -d "$CUDA_LIB_DIR" ]]; then
  export LD_LIBRARY_PATH="${CUDA_LIB_DIR}:${LD_LIBRARY_PATH:-}"
else
  for d in "$HOME"/.apps/cuda-env/lib/python*/site-packages/nvidia; do
    [[ -d "$d/cuda_runtime/lib" ]] || continue
    export LD_LIBRARY_PATH="${d}/cuda_runtime/lib:${d}/cublas/lib:${LD_LIBRARY_PATH:-}"
  done
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  free_mib=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
  if [[ "$free_mib" =~ ^[0-9]+$ ]] && [[ "$free_mib" -lt 7200 ]]; then
    echo "WARNING: only ${free_mib}MiB VRAM free; this config needs ~7.9GB and may OOM." >&2
  fi
fi

if [[ ! -f "$API_KEY_FILE" ]]; then
  mkdir -p "$(dirname "$API_KEY_FILE")"
  (umask 077; python3 -c 'import secrets; print(secrets.token_hex(32))' > "$API_KEY_FILE")
fi
chmod 600 "$API_KEY_FILE" 2>/dev/null || true

exec "$SERVER_BIN" \
  --model "$MODEL" \
  --alias qwen4-gsq-abliterated \
  --host "$HOST" \
  --port "$PORT" \
  --api-key-file "$API_KEY_FILE" \
  --cors-origins localhost \
  --ctx-size 524288 \
  --cache-type-k q4_0 \
  --cache-type-v q4_0 \
  --threads 6 \
  --threads-batch 12 \
  --batch-size 4096 \
  --ubatch-size 256 \
  -C 0xfff \
  --parallel 1 \
  --cache-ram 4096 \
  --load-mode dio \
  --lazy-mode on \
  -ot per_layer_token_embd=CPU \
  --n-gpu-layers 99 \
  --n-cpu-moe 40 \
  --moe-cache-mib 2048 \
  --moe-cache-cpu-share 0.95 \
  --flash-attn on \
  --no-kv-offload \
  --fit off \
  --spec-type draft-mtp \
  --spec-draft-n-max 3 \
  --temp 0.7 \
  --top-p 0.95 \
  --top-k 0 \
  --min-p 0.08 \
  --jinja \
  --reasoning-format auto \
  ${QWEN4_EXTRA:-}
