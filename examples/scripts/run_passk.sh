#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# pass@k 批量评测启动脚本 (按数据集维度求 mean ± std)
#   每题采 n 个样本 -> 无偏估计算该数据集的 pass@k;
#   在「数据集维度」上对各数据集的 pass@k 求 mean ± std (需 >=2 个数据集)。
# 运行:
#   bash examples/scripts/run_passk.sh
# -----------------------------------------------------------------------------
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
set -euo pipefail

# ======================== 可配置参数 ========================

MODEL="./models/Qwen3-0.6B"

DATA=(
  "./score/aime2325/test_25.jsonl"
  # 跨数据集 mean±std 需要 >=2 个数据集; 按需增删 (确认路径存在)
)
DATA_ROOT="./data"
DATASET_NAME="aime2025"

OUTPUT_DIR="./output"

PROMPT_FIELD="${PROMPT_FIELD:-prompt}"
PROMPT_FORMAT="chat"
SYSTEM_PROMPT=""
PROMPT_TEMPLATE=""

BATCH_SIZE=128
MAX_TOKENS=16384
SKIP=0
LIMIT=""

# ---- pass@k 核心参数 ----
NUM_SAMPLES=8            # 每题采样数 n (须 >= max(K_LIST))
K_LIST="1 4 8"           # 要评测的 k (空格分隔)
REPEATS=1               # 每数据集点估计取 repeat 均值; std 来自数据集维度, 故默认 1
STORE_GENERATIONS=0     # 1=把每个样本文本也写盘 (体积大)

# ---- 采样 (pass@k 需 temperature>0) ----
TEMPERATURE=0.6
TOP_P=0.95
TOP_K=20
PRESENCE_PENALTY=0.0
SEED=42                 # 第 r 次 repeat 用 SEED+r

# ---- 残差注入 ----
ALPHA=1.0
RESIDUAL_TOP_K=8
RESIDUAL_ARCH=""
USE_PLUGIN_MODE=0

BASELINE=1              # 1=原生模型; 0=启用注入
INJECT_PHASE="think"
INJECT_LAYER=0
THINK_START_TOKEN="<think>"
THINK_END_TOKEN="</think>"
THINK_START_ID=""
THINK_END_ID=""

# ---- vLLM ----
GPU_MEMORY_UTILIZATION=0.95

# ---- 引擎管理 (移植自 run_evals; 仅多数据集时有意义) ----
# pass@k 的 std 取自数据集维度, 通常是多数据集, 故引擎管理在这里很实用:
#   多数据集 + 同一模型时, REUSE_ENGINE=1 可省去为每个数据集重载权重 (推荐)。
# 1=复用同一个引擎跑所有数据集 (省去重复加载权重; 同模型多数据集推荐, 默认)
# 0=每个数据集重建一个全新引擎 (状态完全隔离/可复现, 但每个数据集都会重载权重)
REUSE_ENGINE=0
# 1=启用 CUDA 确定性算法 (可复现, 略慢)
DETERMINISTIC=1
# 1=设 CUDA_LAUNCH_BLOCKING=1 (进一步提升确定性, 但显著拖慢推理)
CUDA_LAUNCH_BLOCKING=1

PYTHON="${PYTHON:-python}"

# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
cd "${PROJECT_ROOT}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${OUTPUT_DIR}/passk_${TIMESTAMP}"
mkdir -p "${RUN_DIR}"

OUTPUT_FILE="${RUN_DIR}/passk.jsonl"
SUMMARY_FILE="${RUN_DIR}/passk.summary.json"
LOG_FILE="${RUN_DIR}/run.log"

NUM_DATA=${#DATA[@]}

CMD=(
  "${PYTHON}" "${SCRIPT_DIR}/../run_passk.py"
  --model "${MODEL}"
  --data "${DATA[@]}"
  --data-root "${DATA_ROOT}"
  --output-file "${OUTPUT_FILE}"
  --batch-size "${BATCH_SIZE}"
  --max-tokens "${MAX_TOKENS}"
  --num-samples "${NUM_SAMPLES}"
  --k-list ${K_LIST}
  --repeats "${REPEATS}"
  --alpha "${ALPHA}"
  --residual-top-k "${RESIDUAL_TOP_K}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --temperature "${TEMPERATURE}"
  --top-p "${TOP_P}"
  --top-k "${TOP_K}"
  --presence-penalty "${PRESENCE_PENALTY}"
  --prompt-format "${PROMPT_FORMAT}"
  --skip "${SKIP}"
  --inject-phase "${INJECT_PHASE}"
  --inject-layer "${INJECT_LAYER}"
  --seed "${SEED}"
)

if [[ "${NUM_DATA}" -eq 1 ]]; then
  CMD+=(--summary-file "${SUMMARY_FILE}")
  [[ -n "${DATASET_NAME}" ]] && CMD+=(--dataset-name "${DATASET_NAME}")
fi
[[ -n "${PROMPT_FIELD}" ]]    && CMD+=(--prompt-field "${PROMPT_FIELD}")
[[ -n "${SYSTEM_PROMPT}" ]]   && CMD+=(--system-prompt "${SYSTEM_PROMPT}")
[[ -n "${PROMPT_TEMPLATE}" ]] && CMD+=(--prompt-template "${PROMPT_TEMPLATE}")
[[ -n "${LIMIT}" ]]           && CMD+=(--limit "${LIMIT}")
[[ -n "${RESIDUAL_ARCH}" ]]   && CMD+=(--residual-arch "${RESIDUAL_ARCH}")
[[ "${USE_PLUGIN_MODE}" == "1" ]]   && CMD+=(--plugin-mode)
[[ "${BASELINE}" == "1" ]]          && CMD+=(--baseline)
[[ "${STORE_GENERATIONS}" == "1" ]] && CMD+=(--store-generations)
[[ -n "${THINK_START_TOKEN}" ]] && CMD+=(--think-start-token "${THINK_START_TOKEN}")
[[ -n "${THINK_END_TOKEN}" ]]   && CMD+=(--think-end-token "${THINK_END_TOKEN}")
[[ -n "${THINK_START_ID}" ]]    && CMD+=(--think-start-id "${THINK_START_ID}")
[[ -n "${THINK_END_ID}" ]]      && CMD+=(--think-end-id "${THINK_END_ID}")
[[ "${REUSE_ENGINE}" == "1" ]]  && CMD+=(--reuse-engine)
[[ "${DETERMINISTIC}" == "1" ]] && CMD+=(--deterministic)
[[ "${CUDA_LAUNCH_BLOCKING}" == "1" ]] && CMD+=(--cuda-launch-blocking)

echo "Run dir: ${RUN_DIR}  (datasets: ${NUM_DATA}, n=${NUM_SAMPLES}, k=[${K_LIST}], repeats=${REPEATS})"
echo "Command: ${CMD[*]}" | tee "${RUN_DIR}/launch_args.txt"

exec "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
