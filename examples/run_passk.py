#!/usr/bin/env python3
# examples/run_passk.py
# -----------------------------------------------------------------------------
# pass@k 批量评测 (复用 run_batch.py 的引擎构造 / 残差注入 / 确定性设置)。
#
# 定义:
#   * 单次 run: 每题采 n 个样本, 用 Chen et al.(2021) 的无偏估计算 pass@k
#       pass@k = 1 - C(n-c, k) / C(n, k)     (c = n 个样本中正确数)
#     数据集上的 pass@k = 各题 pass@k 的平均。一组 n 样本可同时估多个 k (k<=n)。
#   * 均值±标准差: 整个评测重复 R 次 (每次换 seed), 报告跨 repeat 的 mean ± std
#     (样本标准差, ddof=1)。
#
# 注意:
#   * pass@k 需要采样, temperature 必须 > 0, 否则退化为 pass@1。
#   * 总生成量 = 题数 × n × R, 比普通 accuracy 贵很多, 注意预算。
#
# 用法 (单数据集):
#   python examples/run_passk.py --model <m> --data math500.jsonl \
#       --output-file output/passk/passk.jsonl \
#       --num-samples 8 --k-list 1 4 8 --repeats 3 --temperature 0.7
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from residual_injection.batch import (
    assign_original_indices,
    compute_accuracy,
    extract_final_result,
    load_records_from_file,
    render_prompt,
    slice_records,
)

# 复用 run_batch.py 的引擎与工具 (examples/ 在 sys.path[0], 可直接 import)
from run_batch import build_llm, setup_determinism, format_prompts


DATASET_MAX_TOKENS: Dict[str, int] = {
    # "math500": 4096,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="vLLM residual injection pass@k 批量评测")
    # ---- 数据 / prompt ----
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True, nargs="+")
    p.add_argument("--output-file", required=True, help="输出 JSONL 路径 (多数据集时取其所在目录)")
    p.add_argument("--data-root", default=None)
    p.add_argument("--dataset-name", default=None, help="仅单数据集时有效")
    p.add_argument("--summary-file", default=None)
    p.add_argument("--prompt-field", default=None)
    p.add_argument("--prompt-template", default=None)
    p.add_argument("--prompt-format", choices=["generation", "chat"], default="generation")
    p.add_argument("--system-prompt", default=None)
    p.add_argument("--output-field", default="model_output")
    p.add_argument("--final-result-field", default="final_result")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    # ---- pass@k ----
    p.add_argument("--num-samples", type=int, default=None, dest="num_samples",
                   help="每题采样数 n; 默认取 max(k-list)")
    p.add_argument("--k-list", type=int, nargs="+", default=[1], dest="k_list",
                   help="要评测的 k 值, 如 --k-list 1 4 8 (均需 <= n)")
    p.add_argument("--repeats", type=int, default=3, help="重复评测次数 R, 用于求 mean±std")
    p.add_argument("--store-generations", action="store_true",
                   help="额外把每题每样本的文本写入输出 (体积可能很大, 默认关闭)")
    # ---- 残差注入 (透传给 build_llm) ----
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--residual-top-k", type=int, default=8, dest="residual_top_k")
    p.add_argument("--plugin-mode", action="store_true")
    p.add_argument("--baseline", action="store_true")
    p.add_argument("--inject-layer", type=int, default=-1, dest="inject_layer")
    p.add_argument("--inject-phase", choices=["all", "think"], default="all", dest="inject_phase")
    p.add_argument("--think-start-token", default="<think>", dest="think_start_token")
    p.add_argument("--think-end-token", default="</think>", dest="think_end_token")
    p.add_argument("--think-start-id", type=int, default=None, dest="think_start_id")
    p.add_argument("--think-end-id", type=int, default=None, dest="think_end_id")
    p.add_argument("--residual-arch", default=None)
    # ---- 采样 ----
    p.add_argument("--temperature", type=float, default=0.7, help="pass@k 需 > 0")
    p.add_argument("--top-p", type=float, default=1.0, dest="top_p")
    p.add_argument("--top-k", type=int, default=-1, dest="top_k")
    p.add_argument("--presence-penalty", type=float, default=0.0, dest="presence_penalty")
    p.add_argument("--seed", type=int, default=42, help="基准 seed; 第 r 次 repeat 用 seed+r")
    # ---- vLLM / 引擎 ----
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    p.add_argument("--rebuild-engine-per-dataset", action="store_true", default=True)
    p.add_argument("--reuse-engine", dest="rebuild_engine_per_dataset", action="store_false")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--cuda-launch-blocking", action="store_true")
    return p


def pass_at_k(n: int, c: int, k: int) -> float:
    """Chen et al.(2021) 无偏估计: n 个样本中 c 个正确时的 pass@k。"""
    if c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def derive_paths(output_file: str, label: str, multi: bool) -> Tuple[Path, Path]:
    base = Path(output_file)
    if base.suffix.lower() != ".jsonl":
        raise ValueError("Currently only .jsonl output is supported.")
    if not multi:
        return base, base.with_suffix(".summary.json")
    out = base.parent / f"{label}.passk.jsonl"
    return out, out.with_suffix(".summary.json")


def count_correct(req_output: Any, answer: Any, final_result_field: str) -> Tuple[int, List[str]]:
    """统计一道题的 n 个样本里有多少正确, 顺带返回文本 (用于可选落盘)。"""
    correct = 0
    texts: List[str] = []
    for comp in req_output.outputs:
        text = comp.text
        texts.append(text)
        pred = extract_final_result(text) or text
        if compute_accuracy(pred, answer):
            correct += 1
    return correct, texts


def run_one_dataset(
    llm: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    *,
    data: str,
    label: str,
    n_samples: int,
    k_list: List[int],
    output_path: Path,
    summary_path: Path,
    dataset_name: Optional[str],
) -> Dict[str, Any]:
    from vllm import SamplingParams

    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}. Choose another path.")

    all_records = load_records_from_file(data, data_root=args.data_root, dataset_name=dataset_name)
    records = slice_records(all_records, skip=args.skip, limit=args.limit)
    records = assign_original_indices(records, skip=args.skip)

    # pass@k 需要 answer 评测; 过滤掉没有 answer 的题
    records = [r for r in records if "answer" in r]
    if not records:
        print(f"[{label}] 没有带 answer 的样本, 无法评测 pass@k。")
        return {}

    max_tokens = DATASET_MAX_TOKENS.get(label, args.max_tokens)

    prompts = [
        render_prompt(r, prompt_field=args.prompt_field, prompt_template=args.prompt_template)
        for r in records
    ]
    answers = [r["answer"] for r in records]

    # 按 prompt 长度排序提升填充效率 (records/prompts/answers 同步重排)
    if len(records) > 1:
        order = sorted(range(len(records)), key=lambda i: len(prompts[i]))
        records = [records[i] for i in order]
        prompts = [prompts[i] for i in order]
        answers = [answers[i] for i in order]

    formatted = format_prompts(
        prompts,
        prompt_format=args.prompt_format,
        tokenizer=tokenizer,
        system_prompt=args.system_prompt,
    )

    num_problems = len(records)
    total_batches = (num_problems + args.batch_size - 1) // args.batch_size

    # counts_per_repeat[r][i] = 第 r 次 repeat 中第 i 题的正确样本数
    counts_per_repeat: List[List[int]] = []
    # gens_per_repeat[r][i] = 该题 n 个样本文本 (仅 --store-generations 时填充)
    gens_per_repeat: List[List[List[str]]] = []

    start_time = time.time()
    for r in range(args.repeats):
        seed = (args.seed if args.seed is not None else 0) + r
        sampling = SamplingParams(
            n=n_samples,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
            presence_penalty=args.presence_penalty,
            max_tokens=max_tokens,
            seed=seed,
        )
        counts: List[int] = []
        gens: List[List[str]] = []

        progress = tqdm(range(total_batches), desc=f"{label} rep{r + 1}/{args.repeats}", unit="batch")
        offset = 0
        for _ in progress:
            batch_formatted = formatted[offset : offset + args.batch_size]
            batch_answers = answers[offset : offset + args.batch_size]
            offset += len(batch_formatted)

            outputs = llm.generate(batch_formatted, sampling)
            for req_out, ans in zip(outputs, batch_answers):
                c, texts = count_correct(req_out, ans, args.final_result_field)
                counts.append(c)
                if args.store_generations:
                    gens.append(texts)

            done = len(counts)
            running_p1 = sum(counts) / (done * n_samples) if done else 0.0
            progress.set_postfix(p1=f"{running_p1:.2%}")

        counts_per_repeat.append(counts)
        if args.store_generations:
            gens_per_repeat.append(gens)

    elapsed = time.time() - start_time

    # ---- 写每题明细 (各 repeat 的正确数) ----
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            row = {
                "original_index": rec.get("original_index", i),
                "answer": rec["answer"],
                "n_samples": n_samples,
                "correct_counts": [counts_per_repeat[r][i] for r in range(args.repeats)],
            }
            if args.store_generations:
                row["generations"] = [gens_per_repeat[r][i] for r in range(args.repeats)]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    # ---- 计算 pass@k 的 per-repeat / mean / std ----
    passk_summary: Dict[str, Any] = {}
    for k in k_list:
        per_repeat = []
        for r in range(args.repeats):
            vals = [pass_at_k(n_samples, c, k) for c in counts_per_repeat[r]]
            per_repeat.append(sum(vals) / len(vals))
        mean = statistics.mean(per_repeat)
        std = statistics.stdev(per_repeat) if len(per_repeat) > 1 else 0.0
        passk_summary[str(k)] = {
            "per_repeat": per_repeat,
            "mean": mean,
            "std": std,
        }

    summary = {
        "model": args.model,
        "data": data,
        "dataset": label,
        "output_file": str(output_path),
        "num_problems": num_problems,
        "n_samples": n_samples,
        "repeats": args.repeats,
        "k_list": k_list,
        "pass_at_k": passk_summary,
        "elapsed_seconds": elapsed,
        "max_tokens": max_tokens,
        "baseline": args.baseline,
        "residual_alpha": args.alpha,
        "residual_top_k": args.residual_top_k,
        "inject_phase": args.inject_phase,
        "inject_layer": args.inject_layer,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "seed": args.seed,
        "batch_size": args.batch_size,
    }
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
        f.write("\n")

    # ---- 打印 ----
    print(f"\n[{label}] problems={num_problems}  n={n_samples}  repeats={args.repeats}  "
          f"elapsed={elapsed:.1f}s")
    for k in k_list:
        s = passk_summary[str(k)]
        print(f"  pass@{k:<3} = {s['mean']:.2%} ± {s['std']:.2%}")
    print(f"  summary -> {summary_path}")

    return summary


def main() -> None:
    args = build_parser().parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if args.repeats <= 0:
        raise ValueError("--repeats must be > 0")

    k_list = sorted(set(args.k_list))
    n_samples = args.num_samples if args.num_samples is not None else max(k_list)
    if max(k_list) > n_samples:
        raise ValueError(f"max(k)={max(k_list)} 超过 num-samples={n_samples}; 请增大 --num-samples 或减小 k。")
    if args.temperature <= 0:
        print("[warn] temperature<=0: 所有样本相同, pass@k 将退化为 pass@1。建议 temperature>0。")
    if len(args.data) < 2:
        print("[warn] 只传了 1 个数据集: 跨数据集标准差为 0。"
              "本脚本的 mean±std 取自数据集维度, 请至少传 2 个数据集。")
    # repeats 现在只影响“每个数据集自身”的点估计稳定性 (取 repeat 均值), 非 std 来源。

    setup_determinism(args.deterministic, args.cuda_launch_blocking)

    datasets = args.data
    multi = len(datasets) > 1
    if multi and args.dataset_name:
        print("[warn] --dataset-name 在多数据集模式下被忽略。")

    all_results: Dict[str, Dict[str, Any]] = {}
    llm = tokenizer = None
    try:
        for data in datasets:
            label = Path(data).stem
            dataset_name = args.dataset_name if not multi else None
            output_path, summary_path = derive_paths(args.output_file, label, multi)
            if not multi and args.summary_file:
                summary_path = Path(args.summary_file)

            if llm is None or args.rebuild_engine_per_dataset:
                if llm is not None:
                    from run_batch import cleanup_llm
                    cleanup_llm(llm)
                    llm = None
                print(f"=== [{label}] building vLLM engine ===")
                llm, tokenizer = build_llm(args)

            res = run_one_dataset(
                llm, tokenizer, args,
                data=data, label=label,
                n_samples=n_samples, k_list=k_list,
                output_path=output_path, summary_path=summary_path,
                dataset_name=dataset_name,
            )
            if res:
                all_results[label] = res
    finally:
        if llm is not None:
            from run_batch import cleanup_llm
            cleanup_llm(llm)

    # -----------------------------------------------------------------------
    # 跨数据集汇总: 每个数据集一个 pass@k 点估计 (若 repeats>1 则取其 repeat 均值),
    # 再在「数据集维度」上求 mean ± std。
    # -----------------------------------------------------------------------
    if not all_results:
        return

    labels = list(all_results.keys())
    cross_dataset: Dict[str, Any] = {}
    for k in k_list:
        per_dataset = {lab: all_results[lab]["pass_at_k"][str(k)]["mean"] for lab in labels}
        vals = list(per_dataset.values())
        mean = statistics.mean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        cross_dataset[str(k)] = {"per_dataset": per_dataset, "mean": mean, "std": std}

    agg_path = Path(args.output_file).parent / "passk_summary_all.json"
    with agg_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "model": args.model,
                "k_list": k_list,
                "num_datasets": len(labels),
                "cross_dataset_pass_at_k": cross_dataset,   # 跨数据集 mean±std
                "datasets": all_results,                    # 每个数据集明细
            },
            f,
            ensure_ascii=False,
            indent=2,
        )
        f.write("\n")

    print(f"\n=== pass@k by dataset ({len(labels)} datasets) ===")
    for lab in labels:
        res = all_results[lab]
        parts = [f"pass@{k}={res['pass_at_k'][str(k)]['mean']:.2%}" for k in k_list]
        print(f"  {lab:14}: " + "  ".join(parts))

    print(f"\n=== 跨数据集 mean ± std ===")
    if len(labels) < 2:
        print("  [warn] 只有 1 个数据集, 跨数据集标准差为 0。"
              "要在数据集维度求 std, 请至少传 2 个数据集。")
    for k in k_list:
        c = cross_dataset[str(k)]
        print(f"  pass@{k:<3} = {c['mean']:.2%} ± {c['std']:.2%}")
    print(f"\nAggregate -> {agg_path}")


if __name__ == "__main__":
    main()
