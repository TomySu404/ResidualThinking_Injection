#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$PROJECT_ROOT"
export PYTHONPATH="${PROJECT_ROOT}/src:${PROJECT_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi

usage() {
  cat <<'EOF'
bash examples/run_batch_flex.sh [任务/配置] [选项]
  --list                    查看预设，默认 math500/qwen_single
  --dry-run                 只打印命令
  -m, --model PATH          仅运行指定模型，默认使用 RTI
  -a, --residual-arch NAME  覆盖模型架构
  -d, --dataset NAME        覆盖评测器名称
  --data PATH ...           覆盖数据文件
  -o, --output-dir PATH     输出目录
  --baseline / --no-baseline  仅运行基线 / 仅运行 RTI
  --alpha N  --seed N  --batch-size N  --max-tokens N  --limit N

bash examples/run_batch_flex.sh mbpp/llama --dry-run
EOF
}

if [[ "${1:-}" == --list ]]; then
  for file in "$SCRIPT_DIR"/presets/*/*.conf; do
    name="${file#*/presets/}"
    echo "${name%.conf}"
  done
  exit 0
fi
preset=math500/qwen_single
if [[ $# -gt 0 && "$1" != -* ]]; then preset="$1"; shift; fi
if [[ ! "$preset" =~ ^[a-z0-9_]+/[a-z0-9_]+$ || ! -f "$SCRIPT_DIR/presets/$preset.conf" ]]; then
  echo "未知预设 $preset，请用 --list 查看。" >&2
  exit 2
fi

# 共享参数。预设指定任务、模型列表和各自的生成参数。
OUTPUT_BASE="./output"
OUTPUT_DIR=""
RESIDUAL_ARCH=""
RUN_MULTI=1
BASELINE=0
FILTER=""
DRY_RUN=0
DATA_ROOT="./data"
PROMPT_FIELD="${PROMPT_FIELD:-prompt}"
PROMPT_FORMAT="chat"
SYSTEM_PROMPT=""
PROMPT_TEMPLATE=""
SKIP=0
LIMIT=""
USE_PLUGIN_MODE=0
INJECT_LAYER=0
THINK_START_TOKEN="<think>"
THINK_END_TOKEN="</think>"
THINK_START_ID=""
THINK_END_ID=""
GPU_MEMORY_UTILIZATION=0.95
TOP_K=20
SEED=46
NO_EVAL=0
REUSE_ENGINE=0
DETERMINISTIC=1
PYTHON="${PYTHON:-python}"
REPETITION_PENALTY=1.0
source "$SCRIPT_DIR/presets/$preset.conf"

model_slug() {
  local path="${1%/}"
  basename "${path}" | tr '[:upper:]' '[:lower:]' | sed 's/[^a-z0-9._-]/-/g'
}

# 解析 CLI (可临时覆盖脚本内配置)
while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) usage; exit 0 ;;
    -m|--model) MODEL="$2"; RUN_MULTI=0; shift 2 ;;
    -a|--residual-arch) RESIDUAL_ARCH="$2"; shift 2 ;;
    -d|--dataset) DATASET_NAME="$2"; shift 2 ;;
    -o|--output-dir) OUTPUT_BASE="$2"; OUTPUT_DIR="$2"; shift 2 ;;
    --data)
      DATA=()
      shift
      while [[ $# -gt 0 && "$1" != -* ]]; do
        DATA+=("$1")
        shift
      done
      ;;
    --baseline) FILTER=1; BASELINE=1; shift ;;
    --no-baseline) FILTER=0; BASELINE=0; shift ;;
    --alpha) ALPHA="$2"; shift 2 ;;
    --batch-size) BATCH_SIZE="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --seed)
      if [[ "$2" == "none" || "$2" == "null" ]]; then SEED=""; else SEED="$2"; fi
      shift 2
      ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --inject-phase) INJECT_PHASE="$2"; shift 2 ;;
    --inject-layer) INJECT_LAYER="$2"; shift 2 ;;
    --residual-top-k) RESIDUAL_TOP_K="$2"; shift 2 ;;
    --temperature) TEMPERATURE="$2"; shift 2 ;;
    --top-p) TOP_P="$2"; shift 2 ;;
    --top-k) TOP_K="$2"; shift 2 ;;
    --presence-penalty) PRESENCE_PENALTY="$2"; shift 2 ;;
    --repetition-penalty) REPETITION_PENALTY="$2"; shift 2 ;;
    --num-samples) NUM_SAMPLES="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    --no-eval) NO_EVAL=1; shift ;;
    --reuse-engine) REUSE_ENGINE=1; shift ;;
    --plugin-mode) USE_PLUGIN_MODE=1; shift ;;
    --enable-thinking) ENABLE_THINKING=1; shift ;;
    --disable-thinking) ENABLE_THINKING=0; shift ;;
    *)
      echo "未知参数: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

run_one() {
  local model="$1"
  local residual_arch="$2"
  local output_dir="$3"
  local baseline="$4"

  if [[ -z "${model}" ]]; then
    echo "ERROR: MODEL 未设置" >&2
    exit 1
  fi

  local data_arr=("${DATA[@]}")
  if [[ ${#data_arr[@]} -eq 0 && -n "${DATASET_NAME}" ]]; then
    for candidate in test.jsonl dev.jsonl test_25.jsonl test-400.jsonl; do
      local auto_path="${DATA_ROOT}/${DATASET_NAME}/${candidate}"
      if [[ -f "${auto_path}" ]]; then
        data_arr=("${auto_path}")
        echo "Auto-resolved DATA: ${auto_path}"
        break
      fi
    done
    if [[ ${#data_arr[@]} -eq 0 ]]; then
      echo "ERROR: 未找到数据: ${DATA_ROOT}/${DATASET_NAME}/" >&2
      exit 1
    fi
  fi

  local out_dir="${output_dir}"
  if [[ -z "${out_dir}" ]]; then
    local slug
    slug="$(model_slug "${model}")"
    out_dir="${OUTPUT_BASE}/${DATASET_NAME}/${slug}"
  fi

  local timestamp run_dir output_file summary_file log_file
  timestamp="$(date +%Y%m%d_%H%M%S)"
  run_dir="${out_dir}/batch_${timestamp}"


  output_file="${run_dir}/batch_output.jsonl"
  summary_file="${run_dir}/batch_output.summary.json"
  log_file="${run_dir}/run.log"

  local num_data=${#data_arr[@]}

  cd "${PROJECT_ROOT}"

  local -a cmd=(
    "${PYTHON}" "${SCRIPT_DIR}/run_batch.py"
    --model "${model}"
    --data "${data_arr[@]}"
    --data-root "${DATA_ROOT}"
    --output-file "${output_file}"
    --batch-size "${BATCH_SIZE}"
    --max-tokens "${MAX_TOKENS}"
    --alpha "${ALPHA}"
    --residual-top-k "${RESIDUAL_TOP_K}"
    --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
    --temperature "${TEMPERATURE}"
    --top-p "${TOP_P}"
    --top-k "${TOP_K}"
    --presence-penalty "${PRESENCE_PENALTY}"
    --repetition-penalty "${REPETITION_PENALTY}"
    --num-samples "${NUM_SAMPLES}"
    --passk-temperature "${PASSK_TEMPERATURE}"
    --passk-top-p "${PASSK_TOP_P}"
    --prompt-format "${PROMPT_FORMAT}"
    --skip "${SKIP}"
    --inject-phase "${INJECT_PHASE}"
    --inject-layer "${INJECT_LAYER}"
  )

  if [[ "${num_data}" -eq 1 ]]; then
    cmd+=(--summary-file "${summary_file}")
    [[ -n "${DATASET_NAME}" ]] && cmd+=(--dataset-name "${DATASET_NAME}")
  fi

  [[ -n "${PROMPT_FIELD}" ]] && cmd+=(--prompt-field "${PROMPT_FIELD}")
  [[ -n "${SYSTEM_PROMPT}" ]] && cmd+=(--system-prompt "${SYSTEM_PROMPT}")
  [[ -n "${PROMPT_TEMPLATE}" ]] && cmd+=(--prompt-template "${PROMPT_TEMPLATE}")
  [[ -n "${LIMIT}" ]] && cmd+=(--limit "${LIMIT}")
  [[ -n "${SEED}" ]] && cmd+=(--seed "${SEED}")
  [[ -n "${residual_arch}" ]] && cmd+=(--residual-arch "${residual_arch}")
  [[ "${USE_PLUGIN_MODE}" == "1" ]] && cmd+=(--plugin-mode)
  [[ "${baseline}" == "1" ]] && cmd+=(--baseline)
  [[ "${ENABLE_THINKING}" == "1" ]] && cmd+=(--enable-thinking)
  [[ -n "${THINK_START_TOKEN}" ]] && cmd+=(--think-start-token "${THINK_START_TOKEN}")
  [[ -n "${THINK_END_TOKEN}" ]] && cmd+=(--think-end-token "${THINK_END_TOKEN}")
  [[ -n "${THINK_START_ID}" ]] && cmd+=(--think-start-id "${THINK_START_ID}")
  [[ -n "${THINK_END_ID}" ]] && cmd+=(--think-end-id "${THINK_END_ID}")
  [[ "${NO_EVAL}" == "1" ]] && cmd+=(--no-eval)
  [[ "${REUSE_ENGINE}" == "1" ]] && cmd+=(--reuse-engine)
  [[ "${DETERMINISTIC}" == "1" ]] && cmd+=(--deterministic)
  [[ "${CUDA_LAUNCH_BLOCKING}" == "1" ]] && cmd+=(--cuda-launch-blocking)

  if [[ "$DRY_RUN" == 1 ]]; then
    printf '%q ' "${cmd[@]}"
    printf '\n'
    return
  fi
  mkdir -p "$run_dir"
  {
    echo "========== run_batch_flex =========="
    echo "Model:          ${model}"
    echo "Residual arch:  ${residual_arch:-<auto>}"
    echo "Dataset:        ${DATASET_NAME}"
    echo "Baseline:       ${baseline}"
    echo "Output:         ${run_dir}"
    echo "===================================="
    echo "Command: ${cmd[*]}"
  } | tee "${run_dir}/launch_args.txt"

  "${cmd[@]}" 2>&1 | tee "${log_file}"
}

# 多模型顺序跑
if [[ "${RUN_MULTI}" == "1" && ${#RUNS[@]} -gt 0 ]]; then
  total=${#RUNS[@]}
  idx=0
  for entry in "${RUNS[@]}"; do
    [[ -z "${entry}" || "${entry}" =~ ^[[:space:]]*# ]] && continue
    idx=$((idx + 1))
    IFS='|' read -r run_model run_arch run_slug run_baseline <<< "${entry}"
    [[ -z "$FILTER" || "$run_baseline" == "$FILTER" ]] || continue
    run_arch="${RESIDUAL_ARCH:-$run_arch}"
    mode=ours
    if [[ "$run_baseline" == 1 ]]; then mode=base; fi
    run_out=""
    if [[ -n "${run_slug}" ]]; then
      run_out="${OUTPUT_BASE}/${DATASET_NAME}/${run_slug}/${mode}"
    fi
    echo ""
    echo ">>>>>>>>>> [${idx}/${total}] ${run_model} | ${run_arch:-auto} <<<<<<<<<<"
    run_one "${run_model}" "${run_arch}" "${run_out}" "${run_baseline:-${BASELINE}}"
  done
  exit 0
fi

# 单次跑 (默认)
run_one "${MODEL}" "${RESIDUAL_ARCH}" "${OUTPUT_DIR}" "${BASELINE}"
