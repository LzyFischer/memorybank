#!/usr/bin/env bash
# Launch vLLM with an OpenAI-compatible API server.
# Adjust --max-model-len, --gpu-memory-utilization to your GPU.

MODEL=${MODEL:-Qwen/Qwen2.5-3B-Instruct}
PORT=${PORT:-8000}
MAX_LEN=${MAX_LEN:-8192}
GPU_UTIL=${GPU_UTIL:-0.85}

python -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --port "$PORT" \
    --max-model-len "$MAX_LEN" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --dtype bfloat16
