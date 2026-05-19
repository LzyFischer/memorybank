#!/usr/bin/env bash
# =============================================================================
# MemoryBank on LoCoMo — end-to-end pipeline
#
# 用法:
#   bash run_all.sh                        # 默认参数
#   MODEL=Qwen/Qwen2.5-7B-Instruct bash run_all.sh   # 换大模型
#   SKIP_VLLM=1 bash run_all.sh            # 如果 vLLM 已经在跑了
#   LIMIT=2 bash run_all.sh                # 只跑前 2 条 conversation（调试用）
# =============================================================================

set -euo pipefail

# ──────────────────────────────────────────────────────────────────────────────
# 可配置参数（可通过环境变量覆盖）
# ──────────────────────────────────────────────────────────────────────────────
MODEL="${MODEL:-meta-llama/Llama-3.1-8B-Instruct}"
VLLM_PORT="${VLLM_PORT:-8000}"
VLLM_BASE="http://localhost:${VLLM_PORT}/v1"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-8192}"
GPU_UTIL="${GPU_UTIL:-0.85}"

EMBED_MODEL="${EMBED_MODEL:-sentence-transformers/all-MiniLM-L6-v2}"
TOP_K="${TOP_K:-10}"
MAX_ANSWER_TOKENS="${MAX_ANSWER_TOKENS:-128}"

DATA_DIR="data"
OUTPUT_DIR="outputs"
LOCOMO_FILE="${DATA_DIR}/locomo10.json"
MEMORY_FILE="${OUTPUT_DIR}/memory_bank.json"
PREDICTIONS_FILE="${OUTPUT_DIR}/predictions.json"
EVAL_FILE="${OUTPUT_DIR}/eval_results.json"

LIMIT="${LIMIT:--1}"          # -1 = all conversations
SKIP_VLLM="${SKIP_VLLM:-0}"  # set to 1 if vLLM is already running

# ──────────────────────────────────────────────────────────────────────────────
# 工具函数
# ──────────────────────────────────────────────────────────────────────────────
log()  { echo "[$(date '+%H:%M:%S')] $*"; }
die()  { echo "ERROR: $*" >&2; exit 1; }
hr()   { echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"; }

# ──────────────────────────────────────────────────────────────────────────────
# 0. 前置检查
# ──────────────────────────────────────────────────────────────────────────────
hr
log "STEP 0 — 检查环境"

command -v python  >/dev/null 2>&1 || die "python not found"
command -v pip     >/dev/null 2>&1 || die "pip not found"
command -v curl    >/dev/null 2>&1 || die "curl not found"

log "Python: $(python --version)"
log "Model : ${MODEL}"
log "Embed : ${EMBED_MODEL}"
log "Top-k : ${TOP_K}"

# # ──────────────────────────────────────────────────────────────────────────────
# # 1. 安装依赖
# # ──────────────────────────────────────────────────────────────────────────────
# hr
# log "STEP 1 — 安装 Python 依赖"

# pip install -q \
#     "vllm>=0.6.0" \
#     "openai>=1.40.0" \
#     "sentence-transformers>=3.0.0" \
#     "faiss-cpu>=1.7.4" \
#     "numpy>=1.24" \
#     "tqdm>=4.66"

# log "依赖安装完成"

# ──────────────────────────────────────────────────────────────────────────────
# 2. 下载 LoCoMo 数据
# ──────────────────────────────────────────────────────────────────────────────
hr
log "STEP 2 — 下载 LoCoMo 数据"

mkdir -p "${DATA_DIR}" "${OUTPUT_DIR}"

if [[ -f "${LOCOMO_FILE}" ]]; then
    log "locomo10.json 已存在，跳过下载"
else
    log "正在下载 locomo10.json ..."
    curl -L --progress-bar \
        -o "${LOCOMO_FILE}" \
        "https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json"
    log "下载完成: ${LOCOMO_FILE}"
fi

# 简单验证
python -c "
import json, sys
with open('${LOCOMO_FILE}') as f:
    d = json.load(f)
n = len(d)
total_qa = sum(len(s.get('qa', [])) for s in d)
print(f'  验证通过: {n} conversations, {total_qa} QA items')
" || die "locomo10.json 格式校验失败"

# ──────────────────────────────────────────────────────────────────────────────
# 3. 启动 vLLM
# ──────────────────────────────────────────────────────────────────────────────
hr
log "STEP 3 — 启动 vLLM 服务"

VLLM_PID=""

if [[ "${SKIP_VLLM}" == "1" ]]; then
    log "SKIP_VLLM=1，假设 vLLM 已在 ${VLLM_BASE} 运行"
else
    # 检查端口是否已被占用
    if curl -sf "${VLLM_BASE}/models" >/dev/null 2>&1; then
        log "检测到 ${VLLM_BASE} 已有服务在运行，跳过启动"
    else
        log "启动 vLLM: ${MODEL} on port ${VLLM_PORT} ..."
        python -m vllm.entrypoints.openai.api_server \
            --model "${MODEL}" \
            --port "${VLLM_PORT}" \
            --max-model-len "${MAX_MODEL_LEN}" \
            --gpu-memory-utilization "${GPU_UTIL}" \
            --dtype bfloat16 \
            > "${OUTPUT_DIR}/vllm.log" 2>&1 &
        VLLM_PID=$!
        log "vLLM PID: ${VLLM_PID}，日志: ${OUTPUT_DIR}/vllm.log"

        # 等待服务就绪（最多 5 分钟）
        log "等待 vLLM 服务就绪..."
        WAIT=0
        until curl -sf "${VLLM_BASE}/models" >/dev/null 2>&1; do
            sleep 5
            WAIT=$((WAIT + 5))
            if [[ ${WAIT} -ge 300 ]]; then
                die "vLLM 启动超时（5 分钟）。查看日志: ${OUTPUT_DIR}/vllm.log"
            fi
            echo -n "."
        done
        echo ""
        log "vLLM 就绪！(等待了 ${WAIT}s)"
    fi
fi

# 注册清理函数，脚本结束时自动关闭 vLLM
cleanup() {
    if [[ -n "${VLLM_PID}" ]]; then
        log "关闭 vLLM (PID ${VLLM_PID}) ..."
        kill "${VLLM_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# ──────────────────────────────────────────────────────────────────────────────
# 4. 构建 Memory Bank
# ──────────────────────────────────────────────────────────────────────────────
hr
log "STEP 4 — 构建 Memory Bank（daily + global 摘要、性格分析）"

LIMIT_ARG=""
if [[ "${LIMIT}" != "-1" ]]; then
    LIMIT_ARG="--limit ${LIMIT}"
    log "调试模式: 只处理前 ${LIMIT} 条 conversation"
fi

python -m src.build_memory \
    --data "${LOCOMO_FILE}" \
    --out  "${MEMORY_FILE}" \
    --vllm-base "${VLLM_BASE}" \
    --model "${MODEL}" \
    ${LIMIT_ARG}

log "Memory bank 写入: ${MEMORY_FILE}"

# ──────────────────────────────────────────────────────────────────────────────
# 5. 检索 + QA 推理
# ──────────────────────────────────────────────────────────────────────────────
hr
log "STEP 5 — 建 FAISS 索引 + QA 推理"

python -m src.run_qa \
    --data        "${LOCOMO_FILE}" \
    --memory      "${MEMORY_FILE}" \
    --out         "${PREDICTIONS_FILE}" \
    --vllm-base   "${VLLM_BASE}" \
    --model       "${MODEL}" \
    --embed-model "${EMBED_MODEL}" \
    --top-k       "${TOP_K}" \
    --max-answer-tokens "${MAX_ANSWER_TOKENS}" \
    ${LIMIT_ARG}

log "预测结果写入: ${PREDICTIONS_FILE}"

# ──────────────────────────────────────────────────────────────────────────────
# 6. 评估
# ──────────────────────────────────────────────────────────────────────────────
hr
log "STEP 6 — 评估（F1 / EM / Recall@k）"

python -m src.evaluate \
    --predictions "${PREDICTIONS_FILE}" \
    --data        "${LOCOMO_FILE}" \
    --out         "${EVAL_FILE}"

log "评估结果写入: ${EVAL_FILE}"

# ──────────────────────────────────────────────────────────────────────────────
# 完成
# ──────────────────────────────────────────────────────────────────────────────
hr
log "全部完成！输出文件:"
log "  Memory bank  : ${MEMORY_FILE}"
log "  Predictions  : ${PREDICTIONS_FILE}"
log "  Eval results : ${EVAL_FILE}"
hr
