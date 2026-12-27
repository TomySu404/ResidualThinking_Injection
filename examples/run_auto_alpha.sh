#!/usr/bin/env bash
# =============================================================================
# 自动 α 选取协议（规范重跑用）。详见 experiment_explained/new_experiment.md。
#   每个 (模型, benchmark): 数据洗牌(seed42)切 20%dev/80%test ->
#   dev 上扫 α∈{0.02,0.03,0.5,0.8,1,3,8} 选最优 -> test 上跑 ours+baseline。
#
# 用法:
#   bash run_auto_alpha.sh <benchmark> <model_path> <residual_arch> <kind> <gpu>
#     kind = think  (Qwen3 系, 可 <think>)  |  nothink (Llama/GLM)
# 例:
#   bash run_auto_alpha.sh math500 ./models/Qwen3-8B Qwen3ForResidualInjection think 0
# =============================================================================
set -uo pipefail
PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT" || exit 1
export PYTHONPATH="${PROJECT}/src:${PROJECT}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTORCH_ALLOC_CONF=expandable_segments:True

BENCH="$1"; MODEL="$2"; ARCH="$3"; KIND="$4"; GPU="$5"
TOPK="${TOPK:-8}"                 # residual_top_k 固定 8
DEV_FRAC="${DEV_FRAC:-0.2}"; SPLIT_SEED="${SPLIT_SEED:-42}"
ALPHAS=(0 0.02 0.03 0.5 0.8 1 3 8)   # α=0 即不注入(=baseline), 作为候选; 注入无益时退回 α=0

# benchmark 级: 全集(test) | 专门dev(空=从全集切20%) | dataset | T | top_p | pp | max_tokens | thinking_on(1/0)
case "$BENCH" in
  humaneval) FULL="./score/humaneval/humaneval.jsonl"; DEVFILE=""; DS=humaneval; T=0.6; TP=0.95; PP=0.0; MX=4096; THON=1 ;;
  math500)   FULL="./data_splits/math500/test.jsonl"; DEVFILE="./data_splits/math500/dev.jsonl"; DS=math500; T=0.6; TP=0.95; PP=0.0; MX=8192; THON=1 ;;
  ifeval)    FULL="./data/ifeval/ifeval_test.jsonl"; DEVFILE="./data/ifeval/ifeval_dev.jsonl"; DS=ifeval; T=0.7; TP=0.8;  PP=1.5; MX=4096; THON=0 ;;
  mbpp)      FULL="./score/mbpp/mbpp_sanitized_test.jsonl"; DEVFILE="./score/mbpp/mbpp_sanitized_validation.jsonl"; DS=mbpp; T=0.6; TP=0.95; PP=0.0; MX=4096; THON=1 ;;
  *) echo "unknown benchmark: $BENCH"; exit 1 ;;
esac

# 决定 enable_thinking 与 inject_phase
# thinking 仅当 (模型可think) 且 (benchmark开thinking); 否则 phase=all
if [ "$KIND" = "think" ] && [ "$THON" = "1" ]; then
  THINK="--enable-thinking"; PHASE="think"
else
  THINK=""; PHASE="all"
fi

SLUG=$(basename "${MODEL%/}" | tr '[:upper:]' '[:lower:]')
OUT="./results_auto/${BENCH}/${SLUG}"; mkdir -p "$OUT"
LOG="$OUT/auto_alpha.log"
echo "[auto_alpha] $(date) bench=$BENCH model=$SLUG arch=$ARCH kind=$KIND phase=$PHASE think='$THINK' topk=$TOPK gpu=$GPU" | tee "$LOG"
# 存一份可复现的命令
cat > "$OUT/run.sh" <<RUNEOF
#!/usr/bin/env bash
# 复现命令: bash run_auto_alpha.sh $BENCH $MODEL $ARCH $KIND <gpu>
# 协议: 20%dev(seed=$SPLIT_SEED)扫 α∈{${ALPHAS[*]}} -> 选最优 -> 80%test 跑 base+ours
# 固定: inject_layer=0 residual_top_k=$TOPK phase=$PHASE thinking='$THINK'
#       max_tokens=$MX T=$T top_p=$TP top_k=20 pp=$PP seed=46 batch=${BATCH:-256}
cd "$PROJECT" && bash examples/run_auto_alpha.sh $BENCH "$MODEL" $ARCH $KIND \$1
RUNEOF

# dev/test: 有专门 dev 文件则直接用(dev=DEVFILE, test=FULL全集); 否则从全集切 20%
DEV="$OUT/dev.jsonl"; TEST="$OUT/test.jsonl"
if [ -n "$DEVFILE" ] && [ -f "$DEVFILE" ]; then
  cp "$DEVFILE" "$DEV"; cp "$FULL" "$TEST"
  echo "[split] 用专门 dev 文件: dev=$(wc -l <"$DEV") test(全集)=$(wc -l <"$TEST")"
else
python - "$FULL" "$DEV" "$TEST" "$DEV_FRAC" "$SPLIT_SEED" <<'PY'
import sys, random
full,dev_p,test_p,frac,seed=sys.argv[1],sys.argv[2],sys.argv[3],float(sys.argv[4]),int(sys.argv[5])
lines=[l for l in open(full) if l.strip()]
idx=list(range(len(lines))); random.Random(seed).shuffle(idx)
nd=max(1,int(round(len(lines)*frac))); dev=set(idx[:nd])
fd=open(dev_p,'w'); ft=open(test_p,'w')
for i,l in enumerate(lines): (fd if i in dev else ft).write(l)
print(f"[split] total={len(lines)} dev={nd} test={len(lines)-nd}")
PY
fi
echo "[auto_alpha] dev=$(wc -l <"$DEV") test=$(wc -l <"$TEST")" | tee -a "$LOG"

run_one() {  # alpha subdir data extra... -> acc
  local a="$1" sub="$2" data="$3"; shift 3
  local rd="$OUT/$sub"; mkdir -p "$rd"; cd "$PROJECT"
  CUDA_VISIBLE_DEVICES="$GPU" python -u examples/run_batch.py \
    --model "$MODEL" --data "$data" --dataset-name "$DS" \
    --output-file "$rd/batch_output.jsonl" --summary-file "$rd/batch_output.summary.json" \
    --residual-arch "$ARCH" --prompt-field prompt --prompt-format chat $THINK \
    --batch-size "${BATCH:-256}" --max-tokens "$MX" ${MML:-} ${MNS:-} \
    --gpu-memory-utilization "${GPU_MEM:-0.95}" --temperature "$T" --top-p "$TP" --top-k 20 \
    --presence-penalty "$PP" --num-samples 1 --seed 46 --deterministic \
    "$@" >> "$rd/run.log" 2>&1
  python -c "import json;print('%.4f'%json.load(open('$rd/batch_output.summary.json'))['accuracy'])" 2>/dev/null || echo "NA"
}

echo "[auto_alpha] === dev sweep (n=$(wc -l <"$DEV")) ===" | tee -a "$LOG"
best_a=""; best_acc=-1
for a in "${ALPHAS[@]}"; do
  acc=$(run_one "$a" "dev/a${a}" "$DEV" --alpha "$a" --residual-top-k "$TOPK" --inject-layer 0 --inject-phase "$PHASE" --inject-mode delta)
  echo "  dev α=$a -> $acc" | tee -a "$LOG"
  if [ "$acc" != "NA" ] && awk "BEGIN{exit !($acc>$best_acc)}"; then best_acc=$acc; best_a=$a; fi
done
echo "[auto_alpha] dev 最优 α=$best_a (acc=$best_acc)" | tee -a "$LOG"

echo "[auto_alpha] === test (n=$(wc -l <"$TEST")) α=$best_a ===" | tee -a "$LOG"
ours=$(run_one "$best_a" test_ours "$TEST" --alpha "$best_a" --residual-top-k "$TOPK" --inject-layer 0 --inject-phase "$PHASE" --inject-mode delta)
base=$(run_one 0 test_base "$TEST" --baseline)
echo "[auto_alpha] $(date) RESULT $BENCH/$SLUG: base=$base ours=$ours (α*=$best_a)" | tee -a "$LOG"
python -c "
import json
json.dump({'benchmark':'$BENCH','model':'$SLUG','kind':'$KIND','phase':'$PHASE','top_k':$TOPK,
 'dev_frac':$DEV_FRAC,'split_seed':$SPLIT_SEED,'alpha_candidates':[$(IFS=,; echo "${ALPHAS[*]}")],
 'best_alpha':'$best_a','dev_best_acc':'$best_acc','test_baseline':'$base','test_ours':'$ours'},
 open('$OUT/result.json','w'),indent=2); print('saved $OUT/result.json')" 2>/dev/null
