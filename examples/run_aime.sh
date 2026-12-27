#!/usr/bin/env bash
# AIME2025: 复用对应模型 MATH500 选出的 α* (从 results_auto/math500/<slug>/result.json 读),
# num_samples=8, max_tokens=16384, 全 30 题跑 base+ours。详见 new_experiment.md。
# 用法: bash run_aime.sh <model_path> <residual_arch> <kind> <gpu>
set -uo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT" || exit 1
export PYTHONPATH="${PROJECT}/src:${PROJECT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

MODEL="$1"; ARCH="$2"; KIND="$3"; GPU="$4"
TOPK="${TOPK:-8}"
DATA="./score/aime2325/test_25.jsonl"
[ -f "$DATA" ] || DATA="./data/aime2025/test.jsonl"
SLUG=$(basename "${MODEL%/}" | tr '[:upper:]' '[:lower:]')
OUT="./results_auto/aime2025/${SLUG}"; mkdir -p "$OUT"
LOG="$OUT/run.log"

# 读 MATH500 选出的 α*
M5RES="./results_auto/math500/${SLUG}/result.json"
if [ ! -f "$M5RES" ]; then echo "[aime] 缺 MATH500 result: $M5RES — 先跑 MATH500" | tee "$LOG"; exit 1; fi
ALPHA=$(python -c "import json;print(json.load(open('$M5RES'))['best_alpha'])")
echo "[aime] $(date) model=$SLUG 复用 MATH500 α*=$ALPHA arch=$ARCH kind=$KIND" | tee "$LOG"

# thinking: AIME 开 thinking (仅 think 模型)
if [ "$KIND" = "think" ]; then THINK="--enable-thinking"; PHASE="think"; else THINK=""; PHASE="all"; fi

cat > "$OUT/run.sh" <<RUNEOF
#!/usr/bin/env bash
# 复现: bash examples/run_aime.sh $MODEL $ARCH $KIND <gpu>
# α* 复用 MATH500: $ALPHA ; num_samples=8 max_tokens=16384 T=0.7 top_p=0.8 pp=1.5 topk_resid=$TOPK phase=$PHASE
RUNEOF

run() { # arm
  local arm="$1"; local rd="$OUT/$arm"; mkdir -p "$rd"
  local inj=""
  [ "$arm" = test_base ] && inj="--baseline" || inj="--alpha $ALPHA --residual-top-k $TOPK --inject-layer 0 --inject-phase $PHASE --inject-mode delta"
  cd "$PROJECT"
  CUDA_VISIBLE_DEVICES="$GPU" python -u examples/run_batch.py \
    --model "$MODEL" --data "$DATA" --dataset-name aime2025 \
    --output-file "$rd/batch_output.jsonl" --summary-file "$rd/batch_output.summary.json" \
    --residual-arch "$ARCH" --prompt-field prompt --prompt-format chat $THINK \
    --batch-size 128 --max-tokens 16384 --max-model-len 20480 --max-num-seqs 32 \
    --gpu-memory-utilization "${GPU_MEM:-0.95}" --temperature 0.7 --top-p 0.8 --top-k 20 \
    --presence-penalty 1.5 --num-samples 8 --passk-temperature 0.7 --passk-top-p 0.8 \
    --seed 46 --deterministic $inj >> "$rd/run.log" 2>&1
  python -c "import json;print('%.4f'%json.load(open('$rd/batch_output.summary.json'))['accuracy'])" 2>/dev/null || echo NA
}
ours=$(run test_ours); base=$(run test_base)
echo "[aime] $(date) RESULT $SLUG: base_pass8=$base ours_pass8=$ours (α*=$ALPHA)" | tee -a "$LOG"
python -c "
import json
json.dump({'benchmark':'aime2025','model':'$SLUG','alpha_from_math500':'$ALPHA','num_samples':8,
 'test_baseline_pass8':'$base','test_ours_pass8':'$ours'}, open('$OUT/result.json','w'),indent=2)" 2>/dev/null
