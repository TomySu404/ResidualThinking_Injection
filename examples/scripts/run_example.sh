#!/usr/bin/env bash
# -----------------------------------------------------------------------------
# 启动 examples/run_example.py
# 在下方「可配置参数」区修改变量即可, 无需改 Python 源码。
# 用法:
#   bash examples/scripts/run_example.sh
#   chmod +x examples/scripts/run_example.sh && ./examples/scripts/run_example.sh
# -----------------------------------------------------------------------------
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  export LD_LIBRARY_PATH="$CONDA_PREFIX/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
fi
set -euo pipefail

# ======================== 可配置参数 ========================

# 模型 (HuggingFace 名或本地路径)
MODEL="meta-llama/Llama-3.2-1B-Instruct"

# 残差注入: alpha=0 可作对照组 (计算 Δ 但不注入)
ALPHA=1.0
TOP_K=8

# 0=单进程 enable_residual_injection; 1=插件模式 (需先 pip install -e .)
USE_PLUGIN_MODE=0

# vLLM
GPU_MEMORY_UTILIZATION=0.6

# 采样
TEMPERATURE=0.7
TOP_P=0.9
MAX_TOKENS=128

# Prompt 列表 (每行一条; 留空则使用 Python 内置示例)
# 示例: 取消下面两行注释并删掉 PROMPTS 的空默认
# PROMPTS=(
#   "用一句话解释什么是残差连接。"
#   "Write a haiku about autumn rain."
# )
PROMPTS=()

# Python 解释器 (可改为 python3 或虚拟环境中的绝对路径)
PYTHON="${PYTHON:-python}"

# ============================================================

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"

export PYTHONPATH="${PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

cd "${PROJECT_ROOT}"

CMD=(
  "${PYTHON}" "${SCRIPT_DIR}/../run_example.py"
  --model "${MODEL}"
  --alpha "${ALPHA}"
  --top-k "${TOP_K}"
  --gpu-memory-utilization "${GPU_MEMORY_UTILIZATION}"
  --temperature "${TEMPERATURE}"
  --top-p "${TOP_P}"
  --max-tokens "${MAX_TOKENS}"
)

if [[ "${USE_PLUGIN_MODE}" == "1" ]]; then
  CMD+=(--plugin-mode)
fi

if [[ ${#PROMPTS[@]} -gt 0 ]]; then
  for p in "${PROMPTS[@]}"; do
    CMD+=(--prompt "${p}")
  done
fi

exec "${CMD[@]}"
