#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# 批量推理 + 评测 —— 参数 sweep 版
#   对 (ALPHA × RESIDUAL_TOP_K × INJECT_LAYER × INJECT_PHASE) 做笛卡尔积,
#   每个组合起一个独立的 run_batch.py 进程 (独立输出目录 + 独立 vLLM 引擎)。
#   可选地先单独跑一次 baseline 作为对照。
#   跑完自动汇总各组合的准确率到 sweep_summary.json。
#
# 运行:
#   bash examples/scripts/run_sweep.sh
# 仅打印将要跑的组合而不真正执行:
#   DRY_RUN=1 bash examples/scripts/run_sweep.sh
#
# 注意: baseline 作为所有注入组合的共同对照, 必须可复现 —— 因此 SEED 必须固定,
#       且应与 run_batch.sh 保持一致 (本脚本默认 SEED=46), 否则采样下 baseline
#       会逐次随机, 无法作为参照基准。
# -----------------------------------------------------------------------------
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
# 注意: 不用 set -e —— 单个组合失败不应中断整个 sweep, 失败由 PIPESTATUS 手动捕获。
set -uo pipefail

# ======================== 固定参数 (所有组合共用) ========================

# 模型
MODEL="./models/Qwen3-0.6B"

# 数据: 可填一个或多个文件。多数据集时按文件名 stem 分别输出。
#   单数据集 -> 行为与旧版一致 (尊重 summary / DATASET_NAME)
#   多数据集 -> 每个数据集写 <run_dir>/<stem>.jsonl, 另写 <run_dir>/summary_all.json
# DATA 留空且设置了 DATASET_NAME 时, 会在 DATA_ROOT/<DATASET_NAME>/ 下自动找 test.jsonl 等
DATA=(
  # "./score/mbpp/mbpp_sanitized_test.jsonl"
  # "./score/mbpp/mbpp_sanitized_validation.jsonl"
  "./data/ifeval/ifeval_test.jsonl"
  # "./data/math500/dev.jsonl"
  # "./data/amc2023/test.jsonl"
  # "./data/minerva/test.jsonl"
)
DATA_ROOT="./data"
# 仅单数据集时生效。设置后会走 utils 里对应数据集的 prompt 拼接与评测函数:
#   aime2025 | aime2325 | math500 | minerva | mbpp | humaneval | ifeval
DATASET_NAME="ifeval"

# 输出目录 (自动加时间戳子目录, sweep 的所有组合都在它下面)
OUTPUT_DIR="./output/ifeval/sweep"

# Prompt (未匹配到 utils 评测器时生效; 匹配后由评测器 build_prompt 接管)
PROMPT_FIELD="${PROMPT_FIELD:-prompt}"   # 空则自动从 problem/question 等推导
PROMPT_FORMAT="chat"                     # generation | chat
# 1=启用 Qwen3 思考模式 (chat template 生成 ... 块)
ENABLE_THINKING=0
SYSTEM_PROMPT=""
PROMPT_TEMPLATE=""                       # 例: 'Question: {problem}\nAnswer:'

# 批跑
BATCH_SIZE=128
MAX_TOKENS=4096                        # 可在 run_batch.py 的 DATASET_MAX_TOKENS 里按数据集覆盖
SKIP=0
LIMIT=""                                 # 空=不限制

# 残差注入 (架构 / 模式; 强度等可扫参数见下方 sweep 区)
RESIDUAL_ARCH=""                         # 空=按 config.json 自动选择
USE_PLUGIN_MODE=0

# think 边界 token (plugin 模式下 think 注入必填 THINK_START_ID / THINK_END_ID)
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

PASSK_TEMPERATURE=0.7                     # 仅当上面 TEMPERATURE 保持默认 0 时才生效
PASSK_TOP_P=0.8                         # 仅当上面 TOP_P 保持默认 1.0 时才生效

# 随机种子。
#   sweep 的 baseline 是所有注入组合的共同对照, 必须可复现, 故这里固定为 46
#   (与 run_batch.sh 一致), 让两个脚本的 baseline 输出严格对齐。
#   若确实要测真实能力 (无偏), 再改成 SEED="" 留空。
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

# ======================== SWEEP 区 (要扫什么改这里) ========================
# 把某个轴设成单元素数组即可“不扫”该轴, 例如 ALPHA_SWEEP=(1.0)。
# 组合数 = len(ALPHA_SWEEP) * len(TOPK_SWEEP) * len(LAYER_SWEEP) * len(PHASE_SWEEP)
# (再加上 RUN_BASELINE 的一次)。组合多时记得估算总耗时。

# 是否先单独跑一次 baseline (原生模型, 不注入) 作为对照
RUN_BASELINE=0

# ALPHA_SWEEP=(1.0 0.5 0.002)                # 注入强度 α
# TOPK_SWEEP=(8 16 128)                           # 残差注入 Top-K 软嵌入
# LAYER_SWEEP=(0)                          # 注入层: -1=所有层; 0=第一层; k=第 k 层
# PHASE_SWEEP=("think")                    # all | think

ALPHA_SWEEP=(0.03)                # 注入强度 α
TOPK_SWEEP=(8)                           # 残差注入 Top-K 软嵌入
LAYER_SWEEP=(0)                          # 注入层: -1=所有层; 0=第一层; k=第 k 层
PHASE_SWEEP=("all")                    # all | think

# 只打印组合不执行
DRY_RUN="${DRY_RUN:-0}"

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

cd "${PROJECT_ROOT}"

TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
SWEEP_DIR="${OUTPUT_DIR}/sweep_${TIMESTAMP}"
mkdir -p "${SWEEP_DIR}"
SWEEP_LOG="${SWEEP_DIR}/sweep.log"

NUM_DATA=${#DATA[@]}

# 统计总组合数
N_COMBOS=$(( ${#ALPHA_SWEEP[@]} * ${#TOPK_SWEEP[@]} * ${#LAYER_SWEEP[@]} * ${#PHASE_SWEEP[@]} ))
N_TOTAL=${N_COMBOS}
[[ "${RUN_BASELINE}" == "1" ]] && N_TOTAL=$(( N_TOTAL + 1 ))

echo "Sweep dir: ${SWEEP_DIR}  (datasets: ${NUM_DATA}, pass@${NUM_SAMPLES}, seed=${SEED:-<none>})"
echo "注入组合: ${N_COMBOS}  |  含 baseline 共: ${N_TOTAL} 个 run"
echo "----------------------------------------------------------------------"

# ---------------------------------------------------------------------------
# 跑一个组合
#   run_combo <baseline 0/1> <alpha> <topk> <layer> <phase> <tag> <idx>
# ---------------------------------------------------------------------------
run_combo() {
  local baseline="$1" alpha="$2" topk="$3" layer="$4" phase="$5" tag="$6" idx="$7"
  local run_dir="${SWEEP_DIR}/${tag}"
  local output_file="${run_dir}/batch_output.jsonl"
  local summary_file="${run_dir}/batch_output.summary.json"
  local log_file="${run_dir}/run.log"
  mkdir -p "${run_dir}"

  local cmd=(
    "${PYTHON}" "${SCRIPT_DIR}/../run_batch.py"
    --model "${MODEL}"
    --data "${DATA[@]}"
    --data-root "${DATA_ROOT}"
    --output-file "${output_file}"
    --batch-size "${BATCH_SIZE}"
    --max-tokens "${MAX_TOKENS}"
    --alpha "${alpha}"
    --residual-top-k "${topk}"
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
    --inject-phase "${phase}"
    --inject-layer "${layer}"
  )

  # 单数据集时尊重 --summary-file / --dataset-name
  if [[ "${NUM_DATA}" -eq 1 ]]; then
    cmd+=(--summary-file "${summary_file}")
    [[ -n "${DATASET_NAME}" ]] && cmd+=(--dataset-name "${DATASET_NAME}")
  fi

  [[ -n "${PROMPT_FIELD}" ]]    && cmd+=(--prompt-field "${PROMPT_FIELD}")
  [[ -n "${SYSTEM_PROMPT}" ]]   && cmd+=(--system-prompt "${SYSTEM_PROMPT}")
  [[ -n "${PROMPT_TEMPLATE}" ]] && cmd+=(--prompt-template "${PROMPT_TEMPLATE}")
  [[ -n "${LIMIT}" ]]           && cmd+=(--limit "${LIMIT}")
  # SEED: 与 run_batch.sh 行为一致 —— 非空则传 --seed, 空则不传 (自然随机)。
  [[ -n "${SEED}" ]]            && cmd+=(--seed "${SEED}")
  [[ -n "${RESIDUAL_ARCH}" ]]   && cmd+=(--residual-arch "${RESIDUAL_ARCH}")
  [[ "${USE_PLUGIN_MODE}" == "1" ]] && cmd+=(--plugin-mode)
  [[ "${baseline}" == "1" ]]    && cmd+=(--baseline)
  [[ "${ENABLE_THINKING}" == "1" ]] && cmd+=(--enable-thinking)
  [[ -n "${THINK_START_TOKEN}" ]] && cmd+=(--think-start-token "${THINK_START_TOKEN}")
  [[ -n "${THINK_END_TOKEN}" ]]   && cmd+=(--think-end-token "${THINK_END_TOKEN}")
  [[ -n "${THINK_START_ID}" ]]    && cmd+=(--think-start-id "${THINK_START_ID}")
  [[ -n "${THINK_END_ID}" ]]      && cmd+=(--think-end-id "${THINK_END_ID}")
  [[ "${NO_EVAL}" == "1" ]]       && cmd+=(--no-eval)
  [[ "${REUSE_ENGINE}" == "1" ]]  && cmd+=(--reuse-engine)
  [[ "${DETERMINISTIC}" == "1" ]] && cmd+=(--deterministic)
  [[ "${CUDA_LAUNCH_BLOCKING}" == "1" ]] && cmd+=(--cuda-launch-blocking)

  echo ""
  echo "===== [${idx}/${N_TOTAL}] ${tag} ====="
  echo "Command: ${cmd[*]}" | tee "${run_dir}/launch_args.txt"

  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[dry-run] 跳过执行。"
    return 0
  fi

  "${cmd[@]}" 2>&1 | tee "${log_file}"
  local status=${PIPESTATUS[0]}
  if [[ "${status}" -ne 0 ]]; then
    echo "[sweep] FAILED (exit ${status}): ${tag}" | tee -a "${SWEEP_LOG}"
  else
    echo "[sweep] OK: ${tag}" | tee -a "${SWEEP_LOG}"
  fi
  return 0
}

# ---------------------------------------------------------------------------
# 执行所有组合
# ---------------------------------------------------------------------------
idx=0

# 先跑 baseline (alpha/topk/layer/phase 仅占位, --baseline 下会被 run_batch.py 忽略)
if [[ "${RUN_BASELINE}" == "1" ]]; then
  idx=$(( idx + 1 ))
  run_combo 1 0.0 8 0 "${PHASE_SWEEP[0]}" "baseline" "${idx}"
fi

for phase in "${PHASE_SWEEP[@]}"; do
  for layer in "${LAYER_SWEEP[@]}"; do
    for topk in "${TOPK_SWEEP[@]}"; do
      for alpha in "${ALPHA_SWEEP[@]}"; do
        idx=$(( idx + 1 ))
        tag="a${alpha}_k${topk}_l${layer}_${phase}"
        run_combo 0 "${alpha}" "${topk}" "${layer}" "${phase}" "${tag}" "${idx}"
      done
    done
  done
done

# ---------------------------------------------------------------------------
# 汇总:扫描所有组合的 *.summary.json, 按准确率排序, 写 sweep_summary.json
# ---------------------------------------------------------------------------
if [[ "${DRY_RUN}" == "1" ]]; then
  echo ""
  echo "[dry-run] 完成 (未执行, 未汇总)。"
  exit 0
fi

echo ""
echo "======================== Sweep Summary ========================"
"${PYTHON}" - "${SWEEP_DIR}" <<'PY'
import glob, json, os, sys

sweep_dir = sys.argv[1]
rows = []
for path in sorted(glob.glob(os.path.join(sweep_dir, "**", "*.summary.json"), recursive=True)):
    if os.path.basename(path) == "summary_all.json":
        continue
    try:
        d = json.load(open(path, encoding="utf-8"))
    except Exception:
        continue
    if "datasets" in d:        # run_batch.py 的多数据集总汇总, 跳过
        continue
    rows.append({
        "tag": os.path.basename(os.path.dirname(path)),
        "dataset": d.get("dataset"),
        "baseline": d.get("baseline"),
        "alpha": d.get("residual_alpha"),
        "top_k": d.get("residual_top_k"),
        "layer": d.get("inject_layer"),
        "phase": d.get("inject_phase"),
        "accuracy": d.get("accuracy"),
        "processed": d.get("processed"),
        "correct": d.get("correct"),
    })

rows.sort(key=lambda r: (r["accuracy"] is None, -(r["accuracy"] or 0.0)))

out = os.path.join(sweep_dir, "sweep_summary.json")
json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

hdr = f'{"tag":26} {"dataset":10} {"base":5} {"alpha":6} {"topk":5} {"layer":6} {"phase":6} {"acc":>8} {"n":>6}'
print(hdr)
print("-" * len(hdr))
for r in rows:
    acc = f'{r["accuracy"]:.2%}' if isinstance(r["accuracy"], (int, float)) else "n/a"
    print(f'{str(r["tag"])[:26]:26} {str(r["dataset"]):10} {str(r["baseline"]):5} '
          f'{str(r["alpha"]):6} {str(r["top_k"]):5} {str(r["layer"]):6} '
          f'{str(r["phase"]):6} {acc:>8} {str(r["processed"]):>6}')
print()
print(f"sweep summary -> {out}")
PY
