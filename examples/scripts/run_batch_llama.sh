#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# 批量推理 + 评测启动脚本 (支持多数据集 + run_evals 风格引擎管理 + pass@k)
# 在下方「可配置参数」区修改后运行:
#   bash examples/scripts/run_batch_llama.sh
# -----------------------------------------------------------------------------
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
set -euo pipefail

# ======================== 可配置参数 ========================

# 模型
# MODEL="./models/Qwen3.5-35B-A3B/"
# MODEL="./models/Qwen3.5-27B/"
# MODEL="./models/Qwen3-8B/"
# MODEL="./models/Qwen3-4B/"
# MODEL="./models/Qwen3-0.6B"
MODEL="./models/Llama-3.2-3B-Instruct/LLM-Research/Llama-3.2-3B-Instruct"

# 数据: 可填一个或多个文件。多数据集时按文件名 stem 分别输出。
#   单数据集 -> 行为与旧版一致 (尊重 OUTPUT_FILE / SUMMARY_FILE / DATASET_NAME)
#   多数据集 -> 每个数据集写 RUN_DIR/<stem>.jsonl, 另写 RUN_DIR/summary_all.json
# DATA 留空且设置了 DATASET_NAME 时, 会在 DATA_ROOT/<DATASET_NAME>/ 下自动找 test.jsonl 等
DATA=(
  # "./data/LiveCodeBench/livecodebench_release_v6_test_hard.jsonl"
  # "./data/LiveCodeBench/livecodebench_release_v6_test_medium.jsonl"
  # "./data/LiveCodeBench/livecodebench_release_v6_test_easy.jsonl"
  # "./data/LiveCodeBench/livecodebench_release_v6_test_10.jsonl"
  # "./score/ifeval/if_eval-train.jsonl"
  # "./score/humaneval/humaneval.jsonl"
  # "./score/mbpp/mbpp_sanitized_test.jsonl"
  # "./score/minerva/test.jsonl"
  # "./score/aime2325/test_25.jsonl"
  "./data/math500/test-400.jsonl"
  # "./score/aime2325/test_25.jsonl"
  # "./score/math500/test-1.jsonl"
)
DATA_ROOT="./data"
# 仅单数据集时生效。设置后会走 utils 里对应数据集的 prompt 拼接与评测函数:
#   aime2025 | aime2325 | math500 | minerva | mbpp | humaneval | livecodebench | ifeval
DATASET_NAME="math500"

# 输出目录 (自动加时间戳子目录)
OUTPUT_DIR="./output/ifeval/Llama-3.2-3B"

# Prompt (未匹配到 utils 评测器时生效; 匹配后由评测器 build_prompt 接管)
PROMPT_FIELD="${PROMPT_FIELD:-prompt}"   # 空则自动从 problem/question 等推导
PROMPT_FORMAT="chat"                     # generation | chat
# 1=启用 Qwen3 思考模式 (chat template 生成 ... 块)
ENABLE_THINKING=0
SYSTEM_PROMPT=""
PROMPT_TEMPLATE=""                       # 例: 'Question: {problem}\nAnswer:'

# 批跑
BATCH_SIZE=128
MAX_TOKENS=4096                     # 可在 run_batch.py 的 DATASET_MAX_TOKENS 里按数据集覆盖
SKIP=0
LIMIT=""                                 # 空=不限制

# 残差注入
ALPHA=0.03
RESIDUAL_TOP_K=8
RESIDUAL_ARCH="LlamaForResidualInjection"                         # 空=按 config.json 自动选择
USE_PLUGIN_MODE=0

# baseline: 1=跑原生模型, 不做任何注入/patch/架构覆盖
# think 注入实验请设 BASELINE=0
BASELINE=0

# 注入位置: all=全部生成阶段; think=仅 <think>...</think> 思考阶段
INJECT_PHASE="all"
INJECT_LAYER=0                           # -1=所有层; 0=第一层; k=第 k 层 (0 起始)
THINK_START_TOKEN="<think>"
THINK_END_TOKEN="</think>"
THINK_START_ID=""                        # plugin 模式下 think 必填; 否则由 tokenizer 解析
THINK_END_ID=""

# vLLM
GPU_MEMORY_UTILIZATION=0.95

# 采样 (temperature=0 为贪心; TOP_K=-1 表示 vLLM 不限制)
TEMPERATURE=0.7
TOP_P=0.8
TOP_K=20
PRESENCE_PENALTY=1.5

# ---- pass@k ----
# NUM_SAMPLES=1  -> 贪心/单样本 pass@1 (与旧行为一致)
# NUM_SAMPLES>1  -> pass@k, 每题采样 k 个, 任一正确即算通过
#
# 关于 SEED 与 pass@k 的关系 (重要):
#   * 测「真实 pass@k 能力」(无偏估计) -> 建议 SEED 留空, 让 k 个样本自然随机。
#   * 要「可复现 pass@k」               -> 设 SEED, 每题用 seed+__original_idx,
#                                          再跑一遍得到同样的 k 个样本。
# 关于 TEMPERATURE 与 pass@k:
#   * run_batch.py 的 --passk-temperature/--passk-top-p 只在「未显式改默认值」
#     (temperature==0.0 / top_p==1.0) 时才生效。
#   * 本脚本已显式设 TEMPERATURE/TOP_P (非默认), 故 PASSK_TEMPERATURE/PASSK_TOP_P
#     不会被用到 —— pass@k 直接采用上面的 TEMPERATURE/TOP_P。留作备忘。
NUM_SAMPLES=1

PASSK_TEMPERATURE=0.6                     # 仅当上面 TEMPERATURE 保持默认 0 时才生效
PASSK_TOP_P=0.95                          # 仅当上面 TOP_P 保持默认 1.0 时才生效

# 随机种子 (留空=不固定: pass@k 测真实能力 / 贪心下无影响)
SEED=46

# 评测: 1=跳过 (数据无 answer 时)
NO_EVAL=0

# ---- 引擎管理 (移植自 run_evals; 仅多数据集时有意义) ----
# 1=复用同一个引擎跑所有数据集 (省去重复加载权重; 同模型多数据集推荐, 默认)
# 0=每个数据集重建一个全新引擎 (状态完全隔离/可复现, 但每个数据集都会重载权重)
REUSE_ENGINE=0
# 1=启用 CUDA 确定性算法 (可复现, 略慢)
DETERMINISTIC=1
# 1=设 CUDA_LAUNCH_BLOCKING=1 (进一步提升确定性, 但显著拖慢推理)
CUDA_LAUNCH_BLOCKING=0

PYTHON="${PYTHON:-python}"

# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

# DATA 为空时按 DATASET_NAME 在 DATA_ROOT 下自动解析数据文件
if [[ ${#DATA[@]} -eq 0 && -n "${DATASET_NAME}" ]]; then
  for candidate in test.jsonl dev.jsonl test_25.jsonl test-400.jsonl; do
    auto_path="${DATA_ROOT}/${DATASET_NAME}/${candidate}"
    if [[ -f "${auto_path}" ]]; then
      DATA=("${auto_path}")
      echo "Auto-resolved DATA from DATASET_NAME: ${auto_path}"
      break
    fi
  done
  if [[ ${#DATA[@]} -eq 0 ]]; then
    echo "ERROR: DATA is empty and no file found under ${DATA_ROOT}/${DATASET_NAME}/" >&2
    exit 1
  fi
fi

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="${OUTPUT_DIR}/batch_${TIMESTAMP}"
mkdir -p "${RUN_DIR}"

# 多数据集时 run_batch.py 取 OUTPUT_FILE 的父目录 (RUN_DIR) 派生各数据集文件名
OUTPUT_FILE="${RUN_DIR}/batch_output.jsonl"
SUMMARY_FILE="${RUN_DIR}/batch_output.summary.json"
LOG_FILE="${RUN_DIR}/run.log"

NUM_DATA=${#DATA[@]}

cd "${PROJECT_ROOT}"

CMD=(
  "${PYTHON}" "${SCRIPT_DIR}/../run_batch.py"
  --model "${MODEL}"
  --data "${DATA[@]}"
  --data-root "${DATA_ROOT}"
  --output-file "${OUTPUT_FILE}"
  --batch-size "${BATCH_SIZE}"
  --max-tokens "${MAX_TOKENS}"
  --alpha "${ALPHA}"
  --residual-top-k "${RESIDUAL_TOP_K}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --temperature "${TEMPERATURE}"
  --top-p "${TOP_P}"
  --top-k "${TOP_K}"
  --presence-penalty "${PRESENCE_PENALTY}"
  --num-samples "${NUM_SAMPLES}"
  --passk-temperature "${PASSK_TEMPERATURE}"
  --passk-top-p "${PASSK_TOP_P}"
  --prompt-format "${PROMPT_FORMAT}"
  --skip "${SKIP}"
  --inject-phase "${INJECT_PHASE}"
  --inject-layer "${INJECT_LAYER}"
)

# 仅单数据集时传 --summary-file / --dataset-name (多数据集下二者无意义)
if [[ "${NUM_DATA}" -eq 1 ]]; then
  CMD+=(--summary-file "${SUMMARY_FILE}")
  if [[ -n "${DATASET_NAME}" ]]; then
    CMD+=(--dataset-name "${DATASET_NAME}")
  fi
fi

if [[ -n "${PROMPT_FIELD}" ]]; then
  CMD+=(--prompt-field "${PROMPT_FIELD}")
fi
if [[ -n "${SYSTEM_PROMPT}" ]]; then
  CMD+=(--system-prompt "${SYSTEM_PROMPT}")
fi
if [[ -n "${PROMPT_TEMPLATE}" ]]; then
  CMD+=(--prompt-template "${PROMPT_TEMPLATE}")
fi
if [[ -n "${LIMIT}" ]]; then
  CMD+=(--limit "${LIMIT}")
fi
if [[ -n "${SEED}" ]]; then
  CMD+=(--seed "${SEED}")
fi
if [[ -n "${RESIDUAL_ARCH}" ]]; then
  CMD+=(--residual-arch "${RESIDUAL_ARCH}")
fi
if [[ "${USE_PLUGIN_MODE}" == "1" ]]; then
  CMD+=(--plugin-mode)
fi
if [[ "${BASELINE}" == "1" ]]; then
  CMD+=(--baseline)
fi
if [[ "${ENABLE_THINKING}" == "1" ]]; then
  CMD+=(--enable-thinking)
fi
if [[ -n "${THINK_START_TOKEN}" ]]; then
  CMD+=(--think-start-token "${THINK_START_TOKEN}")
fi
if [[ -n "${THINK_END_TOKEN}" ]]; then
  CMD+=(--think-end-token "${THINK_END_TOKEN}")
fi
if [[ -n "${THINK_START_ID}" ]]; then
  CMD+=(--think-start-id "${THINK_START_ID}")
fi
if [[ -n "${THINK_END_ID}" ]]; then
  CMD+=(--think-end-id "${THINK_END_ID}")
fi
if [[ "${NO_EVAL}" == "1" ]]; then
  CMD+=(--no-eval)
fi

# 引擎管理开关
if [[ "${REUSE_ENGINE}" == "1" ]]; then
  CMD+=(--reuse-engine)
fi
if [[ "${DETERMINISTIC}" == "1" ]]; then
  CMD+=(--deterministic)
fi
if [[ "${CUDA_LAUNCH_BLOCKING}" == "1" ]]; then
  CMD+=(--cuda-launch-blocking)
fi

echo "Run dir: ${RUN_DIR}  (datasets: ${NUM_DATA}, pass@${NUM_SAMPLES})"
echo "Command: ${CMD[*]}" | tee "${RUN_DIR}/launch_args.txt"

exec "${CMD[@]}" 2>&1 | tee "${LOG_FILE}"
