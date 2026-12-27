#!/usr/bin/env bash
# 复现命令: bash run_auto_alpha.sh math500 ./models/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct LlamaForResidualInjection nothink <gpu>
# 协议: 20%dev(seed=42)扫 α∈{0 0.02 0.03 0.5 0.8 1 3 8} -> 选最优 -> 80%test 跑 base+ours
# 固定: inject_layer=0 residual_top_k=8 phase=all thinking=''
#       max_tokens=8192 T=0.6 top_p=0.95 top_k=20 pp=0.0 seed=46 batch=128
cd "$(dirname "$0")/../../../../" && bash examples/run_auto_alpha.sh math500 "./models/Meta-Llama-3.1-8B-Instruct/LLM-Research/Meta-Llama-3.1-8B-Instruct" LlamaForResidualInjection nothink $1
