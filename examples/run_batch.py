#!/usr/bin/env python3
# examples/run_batch.py
# -----------------------------------------------------------------------------
# 基于 vLLM + residual injection 的批量推理与评测。
#
# 本版在原单数据集脚本基础上,移植了 eval_checkpoints.py 中 run_evals 的「引擎
# 管理」思路:
#   - 支持一次传入多个数据集 (--data a.jsonl b.jsonl ...)
#   - 每个数据集可选择性地重建一个全新的 vLLM 引擎 (隔离状态 / 可复现),
#     用完即 del + empty_cache;或复用同一个引擎 (省去重复加载权重)。
#   - 统一的 CUDA 确定性设置。
#   - pass@k: 每题采样 k 个, 任一正确即算通过 (移植自 eval_with_vllm)。
#
# 与 eval_checkpoints.py 的差异点 (移植时已处理):
#   1) 残差注入必须在构造 LLM 之前完成 setup,且 hf_overrides 要按模型算出;
#      think 模式的 token id 又得在拿到 tokenizer 之后回填。这一整块都封装进
#      build_llm(),所以「重建引擎」= 重新走完整套注入 setup。
#   2) 残差注入依赖 monkeypatch 的 python forward,故必须 enforce_eager=True,
#      不能让 vLLM 走 cudagraph / compile,否则注入会被绕过。
#   3) --seed 只用于引擎层 (LLM 初始化, 影响权重加载/底层 RNG 的可复现性)。
#      采样层 (SamplingParams) 永远 seed=None, 即采样始终自然随机, 用于测真实
#      pass@k 能力。「引擎固定 + 采样随机」是当前固定行为, 不再做 per-prompt seed。
#
# 用法示例:
#   # 单数据集 (贪心 pass@1)
#   python examples/run_batch.py --model <m> --data dev.jsonl \
#       --output-file output/batch_output.jsonl
#
#   # pass@k (采样自然随机; 可选 --seed 固定引擎初始化)
#   python examples/run_batch.py --model <m> --data math500.jsonl \
#       --num-samples 8 --temperature 0.7 --seed 42 \
#       --output-file output/run/batch_output.jsonl
#
#   # 多数据集:输出写到 --output-file 所在目录,按数据集文件名分文件
#   python examples/run_batch.py --model <m> \
#       --data math500.jsonl amc2023.jsonl minerva.jsonl \
#       --output-file output/run/batch_output.jsonl
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm

from residual_injection.batch import (
    assign_original_indices,
    chunk_records,
    compute_accuracy,
    extract_final_result,
    load_records_from_file,
    render_prompt,
    resolve_data_file,
    slice_records,
    write_jsonl_record,
)
from utils.registry import get_evaluator, is_code_evaluator, is_math_evaluator, resolve_evaluator_name
from utils.timeout import time_limit, EvalTimeout


# 呼应 eval_checkpoints.py 的 MAX_NEW_TOKENS:按数据集标签覆盖 max_tokens。
# 标签取数据文件的 stem (不含扩展名)。未列出的数据集回退到 --max-tokens。
DATASET_MAX_TOKENS: Dict[str, int] = {
    # "aime2325": 32768,
    # "math500": 2048,
    # "minerva": 8192,
}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="vLLM residual injection 批量推理与评测")
    p.add_argument("--model", required=True, help="HuggingFace 模型名或本地路径")
    p.add_argument(
        "--data",
        required=True,
        nargs="+",
        help="一个或多个数据文件路径 (.jsonl / .json),或相对 data-root 的文件名",
    )
    p.add_argument("--output-file", required=True, help="输出 JSONL 路径 (多数据集时取其所在目录)")
    p.add_argument(
        "--data-root",
        default=None,
        help="数据根目录; 与 --dataset-name 配合解析相对路径的 --data",
    )
    p.add_argument(
        "--dataset-name",
        default=None,
        help="数据集名称: 解析 <data-root>/<name>/<data>, 并启用 utils 中对应 prompt/评测 (仅单数据集时有效)",
    )
    p.add_argument("--summary-file", default=None, help="汇总 JSON, 默认 <output>.summary.json")
    p.add_argument("--prompt-field", default=None, help="用作 prompt 的字段名")
    p.add_argument(
        "--prompt-template",
        default=None,
        help="Python format 模板, 如 'Question: {problem}\\nAnswer:'",
    )
    p.add_argument(
        "--prompt-format",
        choices=["generation", "chat"],
        default="generation",
        help="generation=原文; chat=apply_chat_template",
    )
    p.add_argument("--system-prompt", default=None, help="chat 模式下的 system prompt")
    p.add_argument(
        "--enable-thinking",
        action="store_true",
        help="chat template 启用 Qwen3 思考模式 (生成 ...)",
    )
    p.add_argument("--output-field", default="model_output", help="模型输出写入的字段名")
    p.add_argument("--final-result-field", default="final_result", help="抽取答案的字段名")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=512, help="最大生成 token 数 (可被 DATASET_MAX_TOKENS 覆盖)")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.6)
    p.add_argument("--max-model-len", type=int, default=None, help="限制引擎上下文长度, 压低 KV cache 显存 (默认模型原生)")
    p.add_argument("--max-num-seqs", type=int, default=None, help="并发序列上限, 压低显存峰值")
    p.add_argument("--skip", type=int, default=0)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--alpha", type=float, default=1.0, help="注入强度 α")
    p.add_argument(
        "--residual-top-k",
        type=int,
        default=8,
        dest="residual_top_k",
        help="残差注入 Top-K 软嵌入 (与采样 top-k 无关)",
    )
    p.add_argument("--plugin-mode", action="store_true", help="vLLM 插件模式")
    p.add_argument(
        "--baseline",
        action="store_true",
        help="跑原生 baseline 模型: 完全不做残差注入, 不打 patch, 不覆盖架构",
    )
    p.add_argument(
        "--inject-layer",
        type=int,
        default=-1,
        dest="inject_layer",
        help="注入层: -1=所有层(默认); 0=第一层; k=第 k 层 (0 起始)",
    )
    p.add_argument(
        "--inject-phase",
        choices=["all", "think"],
        default="all",
        dest="inject_phase",
        help="注入位置: all=全部生成阶段; think=仅 <think>...</think> 思考阶段",
    )
    p.add_argument("--think-start-token", default="<think>", dest="think_start_token")
    p.add_argument("--think-end-token", default="</think>", dest="think_end_token")
    p.add_argument("--think-start-id", type=int, default=None, dest="think_start_id")
    p.add_argument("--think-end-id", type=int, default=None, dest="think_end_id")
    p.add_argument(
        "--inject-mode",
        choices=["delta", "random_noise"],
        default="delta",
        dest="inject_mode",
        help="delta=真实Δ(默认); random_noise=等范数随机向量(消融实验)",
    )
    p.add_argument("--no-eval", action="store_true", help="跳过准确率评测 (无 answer 字段时)")
    # sampling (vLLM SamplingParams)
    p.add_argument("--temperature", type=float, default=0.0, help="0 表示贪心")
    p.add_argument("--top-p", type=float, default=1.0, dest="top_p")
    p.add_argument("--top-k", type=int, default=-1, dest="top_k", help="vLLM 采样 top-k; -1 表示不限制")
    p.add_argument("--presence-penalty", type=float, default=0.0, dest="presence_penalty")
    p.add_argument("--repetition-penalty", type=float, default=1.0, dest="repetition_penalty")
    p.add_argument(
        "--seed",
        type=int,
        default=None,
        help="仅用于引擎层 (LLM 初始化) 的可复现; 采样层始终 seed=None (自然随机)。",
    )
    # --- pass@k (移植自 eval_checkpoints.py) ---
    p.add_argument(
        "--num-samples",
        type=int,
        default=1,
        dest="num_samples",
        help="pass@k: 每题采样数。1=贪心 pass@1(默认); >1=pass@k, 任一样本正确即算通过。",
    )
    p.add_argument(
        "--passk-temperature",
        type=float,
        default=0.7,
        dest="passk_temperature",
        help="pass@k (num-samples>1) 默认温度, 仅当未显式传 --temperature 时生效。",
    )
    p.add_argument(
        "--passk-top-p",
        type=float,
        default=0.95,
        dest="passk_top_p",
        help="pass@k (num-samples>1) 默认 top-p, 仅当未显式传 --top-p 时生效。",
    )
    p.add_argument(
        "--residual-arch",
        default=None,
        help="覆盖自动检测的 residual 架构名 (LlamaForResidualInjection / Qwen3ForResidualInjection)",
    )
    # --- 引擎管理 (移植自 run_evals) ---
    p.add_argument(
        "--rebuild-engine-per-dataset",
        action="store_true",
        default=True,
        help="每个数据集重建一个全新引擎 (隔离/可复现, 但每个数据集都会重载权重)。默认开启。",
    )
    p.add_argument(
        "--reuse-engine",
        dest="rebuild_engine_per_dataset",
        action="store_false",
        help="复用同一个引擎跑所有数据集 (省去重复加载权重; 同模型多数据集推荐)。",
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        help="启用 CUDA 确定性算法 + cublas workspace 配置 (可复现, 略慢)。",
    )
    p.add_argument(
        "--cuda-launch-blocking",
        action="store_true",
        help="设 CUDA_LAUNCH_BLOCKING=1。能进一步提升确定性, 但会显著拖慢推理, 默认关闭。",
    )
    p.add_argument(
        "--per-sample-timeout",
        type=float,
        default=300.0,
        dest="per_sample_timeout",
        help="单条样本评测超时(秒), 超时判错并跳过; <=0 关闭。",
    )
    return p


# ---------------------------------------------------------------------------
# 确定性 (移植自 run_evals 顶部那几行环境设置)
# ---------------------------------------------------------------------------
def setup_determinism(deterministic: bool, cuda_launch_blocking: bool) -> None:
    if not deterministic and not cuda_launch_blocking:
        return
    import torch

    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        # warn_only=True: vLLM 内部若有不支持确定性的 kernel 会回退而非报错
        torch.use_deterministic_algorithms(True, warn_only=True)
    if cuda_launch_blocking:
        os.environ.setdefault("CUDA_LAUNCH_BLOCKING", "1")


def resolve_token_id(tokenizer: Any, token: str) -> Optional[int]:
    """尽量把一个标记字符串解析成单个 token id; 失败 (未知或多 token) 返回 None。"""
    try:
        tid = tokenizer.convert_tokens_to_ids(token)
        unk = getattr(tokenizer, "unk_token_id", None)
        if isinstance(tid, int) and tid >= 0 and tid != unk:
            return tid
    except Exception:
        pass
    try:
        ids = tokenizer.encode(token, add_special_tokens=False)
    except Exception:
        return None
    return ids[0] if len(ids) == 1 else None


def setup_residual_injection(
    alpha: float,
    top_k: int,
    plugin_mode: bool,
    *,
    inject_phase: str = "all",
    think_start_id: Optional[int] = None,
    think_end_id: Optional[int] = None,
    inject_layer: int = -1,
    inject_mode: str = "delta",
) -> None:
    if plugin_mode:
        os.environ["RESIDUAL_INJECTION_ALPHA"] = str(alpha)
        os.environ["RESIDUAL_INJECTION_TOP_K"] = str(top_k)
        os.environ["RESIDUAL_INJECTION_ENABLED"] = "1"
        os.environ["RESIDUAL_INJECTION_PHASE"] = inject_phase
        os.environ["RESIDUAL_INJECTION_LAYER"] = str(inject_layer)
        os.environ["RESIDUAL_INJECTION_MODE"] = inject_mode
        if think_start_id is not None:
            os.environ["RESIDUAL_INJECTION_THINK_START_ID"] = str(think_start_id)
        if think_end_id is not None:
            os.environ["RESIDUAL_INJECTION_THINK_END_ID"] = str(think_end_id)
    else:
        from residual_injection import enable_residual_injection
        from residual_injection.config import set_config

        enable_residual_injection(alpha=alpha, top_k=top_k)
        set_config(
            inject_phase=inject_phase,
            think_start_id=think_start_id,
            think_end_id=think_end_id,
            inject_layer=inject_layer,
            inject_mode=inject_mode,
        )


# ---------------------------------------------------------------------------
# 引擎构造:封装 残差注入 setup + LLM 构造 + think id 回填
# 这是「引擎管理」的核心 —— 每次重建引擎都完整走一遍。
# ---------------------------------------------------------------------------
def build_llm(args: argparse.Namespace) -> Tuple[Any, Any]:
    from vllm import LLM

    if args.baseline:
        print("[baseline] residual injection DISABLED — 使用 vLLM 原生模型。")
        hf_overrides: dict = {}
    else:
        setup_residual_injection(
            args.alpha,
            args.residual_top_k,
            args.plugin_mode,
            inject_phase=args.inject_phase,
            think_start_id=args.think_start_id,
            think_end_id=args.think_end_id,
            inject_layer=args.inject_layer,
            inject_mode=args.inject_mode,
        )
        print(f"[residual] alpha={args.alpha}, residual_top_k={args.residual_top_k}")
        from residual_injection import hf_overrides_for_model

        hf_overrides = hf_overrides_for_model(args.model, arch=args.residual_arch)
        print(f"Residual architecture: {hf_overrides['architectures'][0]}")

    llm_kwargs = dict(
        model=args.model,
        enforce_eager=True,            # 残差注入依赖 python forward, 不可关闭
        enable_chunked_prefill=False,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        hf_overrides=hf_overrides,
    )
    if args.max_model_len is not None:
        llm_kwargs["max_model_len"] = args.max_model_len
        print(f"[engine] max_model_len={args.max_model_len}")
    if args.max_num_seqs is not None:
        llm_kwargs["max_num_seqs"] = args.max_num_seqs
        print(f"[engine] max_num_seqs={args.max_num_seqs}")
    # if not args.baseline:
    #     llm_kwargs["enforce_eager"] = True
    #     llm_kwargs["enable_chunked_prefill"] = False
    # else:
    #     # baseline 走 vLLM 默认优化路径
    #     pass
    # 引擎层 seed: --seed 仅作用于此处 (LLM 初始化的可复现)。
    # vLLM >=0.17: seed 必须是 int，不能显式传 None
    llm_kwargs["trust_remote_code"] = True
    if args.seed is not None:
        llm_kwargs["seed"] = args.seed
        print(f"[engine] seed={args.seed} (仅引擎层; 采样层始终随机)")
    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    # think 模式 (单进程): tokenizer 解析边界 token id 后回填全局 CONFIG。
    if not args.baseline and args.inject_phase == "think" and not args.plugin_mode:
        from residual_injection.config import set_config

        start_id = args.think_start_id
        end_id = args.think_end_id
        if start_id is None:
            start_id = resolve_token_id(tokenizer, args.think_start_token)
        if end_id is None:
            end_id = resolve_token_id(tokenizer, args.think_end_token)
        if start_id is None or end_id is None:
            raise ValueError(
                f"无法解析 think 边界 token id "
                f"(start={args.think_start_token!r}->{start_id}, "
                f"end={args.think_end_token!r}->{end_id})。"
                f"请用 --think-start-id/--think-end-id 指定。"
            )
        set_config(inject_phase="think", think_start_id=start_id, think_end_id=end_id)
        print(f"[residual] think-only injection: start_id={start_id}, end_id={end_id}")

    return llm, tokenizer


def cleanup_llm(llm: Any) -> None:
    """尽量释放引擎占用的 GPU 显存 (移植自 run_evals 的 del + empty_cache)。"""
    import torch

    try:
        del llm
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def format_prompts(
    prompts: List[str],
    *,
    prompt_format: str,
    tokenizer: Any,
    system_prompt: Optional[str],
    enable_thinking: bool = False,
) -> List[str]:
    if prompt_format == "generation":
        return prompts

    formatted: List[str] = []
    for i, text in enumerate(prompts):
        messages: List[Dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": text})
        kwargs: Dict[str, Any] = {
            "tokenize": False,
            "add_generation_prompt": True,
        }
        if enable_thinking:
            kwargs["enable_thinking"] = True
        rendered = tokenizer.apply_chat_template(messages, **kwargs)
        formatted.append(rendered if isinstance(rendered, str) else str(rendered))
    return formatted


def write_summary(summary_path: Path, **fields: Any) -> None:
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(fields, f, ensure_ascii=False, indent=2)
        f.write("\n")


def resolve_dataset_evaluator(
    dataset_name: Optional[str],
    label: str,
) -> Tuple[Optional[Any], Optional[str]]:
    """按 dataset_name 或文件 stem (label) 查找 utils 评测器。"""
    for name in (dataset_name, label):
        if name and resolve_evaluator_name(name):
            ev = get_evaluator(name)
            if ev is not None:
                return ev, name
    return None, None


def load_dataset_records(
    data: str,
    *,
    data_root: Optional[str],
    dataset_name: Optional[str],
    evaluator: Optional[Any],
    skip: int,
    limit: Optional[int],
) -> List[Dict]:
    if evaluator is not None:
        path = resolve_data_file(data, data_root=data_root, dataset_name=dataset_name)
        records = evaluator.load_dataset(str(path))
    else:
        records = load_records_from_file(data, data_root=data_root, dataset_name=dataset_name)
    records = slice_records(records, skip=skip, limit=limit)
    return assign_original_indices(records, skip=skip)


def build_evaluator_prompts(
    records: List[Dict],
    evaluator: Any,
    tokenizer: Any,
    *,
    enable_thinking: bool = True,
) -> List[str]:
    prompts: List[str] = []
    for i, r in enumerate(records):
        if is_math_evaluator(evaluator):
            prompt = evaluator.build_prompt(
                tokenizer, evaluator.get_question(r), enable_thinking=enable_thinking
            )
        else:
            prompt = evaluator.build_prompt(tokenizer, r, enable_thinking=enable_thinking)
        if i == 0:
            print(
                f"[build_evaluator_prompts] evaluator={evaluator.eval_name} "
                f"enable_thinking={enable_thinking} (仅打印首条)"
            )
            print(f"[build_evaluator_prompts] sample=0 rendered=\n{prompt}\n{'=' * 60}")
        prompts.append(prompt)
    return prompts


# ---------------------------------------------------------------------------
# pass@k 判分:对单条记录的 k 个样本做 any-correct 评分
# (对应 eval_with_vllm 里的内层循环 + score_with_evaluator)
# ---------------------------------------------------------------------------
def _is_correct_with_timeout(fn, *fn_args, timeout: float) -> bool:
    """调用判分函数, 超时则记为错误 (返回 False), 不拖垮整批。"""
    try:
        with time_limit(timeout):
            return bool(fn(*fn_args))
    except EvalTimeout:
        return False

def score_samples(
    evaluator: Optional[Any],
    record: Dict,
    completions: List[Any],
    *,
    output_field: str,
    final_result_field: str,
    no_eval: bool,
    timeout: float = 20.0,
) -> Tuple[Dict, bool]:
    """对一题的 k 个样本评分。

    返回 (row, any_correct)。row 的主字段沿用 *第一个* 样本 (与
    eval_checkpoints.py 一致), 完整 k 样本信息存入 row["pass_at_k_samples"]。
    """
    texts = [c.text for c in completions]
    per_sample: List[Dict[str, Any]] = []
    any_correct = False

    if evaluator is not None and not no_eval:
        if is_math_evaluator(evaluator):
            ground_truth = evaluator.extract_ground_truth(record)
            for text in texts:
                prediction = evaluator.extract_answer(text)
                correct = _is_correct_with_timeout(
                    evaluator.is_correct, prediction, ground_truth, record, timeout=timeout
                )
                any_correct = any_correct or correct
                per_sample.append(
                    {"completion": text, "prediction": prediction, "is_correct": correct}
                )
            ground_truth_extracted = ground_truth
        else:
            ground_truth_extracted = None
            for text in texts:
                extracted = evaluator.extract_code_block(text)
                correct = _is_correct_with_timeout(
                    evaluator.is_correct, extracted, record, timeout=timeout
                )
                any_correct = any_correct or correct
                per_sample.append(
                    {"completion": text, "prediction": extracted, "is_correct": correct}
                )
    elif not no_eval and "answer" in record:
        for text in texts:
            pred = extract_final_result(text) or text
            correct = _is_correct_with_timeout(
                    evaluator.is_correct, pred, record, timeout=timeout
                )
            any_correct = any_correct or correct
            per_sample.append(
                {"completion": text, "prediction": extract_final_result(text), "is_correct": correct}
            )
        ground_truth_extracted = None
    else:
        # 无评测:仅记录文本
        for text in texts:
            per_sample.append(
                {"completion": text, "prediction": extract_final_result(text), "is_correct": False}
            )
        ground_truth_extracted = None

    # 主字段沿用第一个样本
    row = dict(record)
    first_text = texts[0]
    row[output_field] = first_text
    if evaluator is not None and not no_eval and is_math_evaluator(evaluator):
        row["prediction_extracted"] = per_sample[0]["prediction"]
        row["ground_truth_extracted"] = ground_truth_extracted
        row[final_result_field] = per_sample[0]["prediction"] or ""
    elif evaluator is not None and not no_eval:
        row[final_result_field] = per_sample[0]["prediction"] or ""
    else:
        row[final_result_field] = extract_final_result(first_text)

    if not no_eval:
        row["is_correct"] = any_correct

    # token 计数沿用第一个样本
    token_ids = getattr(completions[0], "token_ids", None)
    if token_ids is not None:
        row[f"{output_field}_token_count"] = len(token_ids)

    # k>1 时存全部样本 (k==1 时省略, 保持与原单样本输出一致)
    if len(completions) > 1:
        row["pass_at_k_samples"] = per_sample

    return row, any_correct


# ---------------------------------------------------------------------------
# 单数据集评测 (对应 eval_checkpoints.py 的 eval_with_vllm)
# ---------------------------------------------------------------------------
def run_one_dataset(
    llm: Any,
    tokenizer: Any,
    args: argparse.Namespace,
    *,
    data: str,
    label: str,
    output_path: Path,
    summary_path: Path,
    dataset_name: Optional[str],
) -> Dict[str, Any]:
    from vllm import SamplingParams

    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}. Choose another path.")

    evaluator, eval_key = resolve_dataset_evaluator(dataset_name, label)
    if evaluator is not None:
        print(f"[{label}] 使用 utils 评测器: {evaluator.eval_name} (dataset={eval_key})")
        if args.prompt_template or args.prompt_field:
            print(f"[{label}] [warn] 已启用 utils 评测器, 忽略 --prompt-field/--prompt-template")
    elif dataset_name and resolve_evaluator_name(dataset_name) is None:
        print(f"[{label}] [warn] 未知 DATASET_NAME={dataset_name!r}, 回退通用 prompt/评测")

    records = load_dataset_records(
        data,
        data_root=args.data_root,
        dataset_name=dataset_name,
        evaluator=evaluator,
        skip=args.skip,
        limit=args.limit,
    )
    if not records:
        print(f"[{label}] No records to process.")
        return {"processed": 0, "correct": 0, "accuracy": 0.0, "elapsed_seconds": 0.0}

    max_tokens = DATASET_MAX_TOKENS.get(label, args.max_tokens)
    if evaluator is not None and eval_key:
        max_tokens = DATASET_MAX_TOKENS.get(eval_key, max_tokens)

    if evaluator is not None:
        prompts = build_evaluator_prompts(
            records, evaluator, tokenizer, enable_thinking=args.enable_thinking
        )
        use_chat_format = False
    else:
        prompts = [
            render_prompt(r, prompt_field=args.prompt_field, prompt_template=args.prompt_template)
            for r in records
        ]
        use_chat_format = args.prompt_format == "chat"
    # 按 prompt 长度排序, 提升 batch 内填充效率
    if len(records) > 1:
        order = sorted(range(len(records)), key=lambda i: len(prompts[i]))
        records = [records[i] for i in order]
        prompts = [prompts[i] for i in order]

    # --- pass@k 采样配置 (移植自 eval_with_vllm) ---
    use_passk = args.num_samples > 1
    # 未显式传 --temperature/--top-p 时, pass@k 用专用默认值; 否则尊重用户。
    temperature = args.temperature
    top_p = args.top_p
    if use_passk:
        if args.temperature == 0.0:   # 用户没改默认贪心温度 -> 用 pass@k 温度
            temperature = args.passk_temperature
        if args.top_p == 1.0:         # 用户没改默认 top-p -> 用 pass@k top-p
            top_p = args.passk_top_p
        print(
            f"[{label}] pass@{args.num_samples}: temperature={temperature}, "
            f"top_p={top_p}, sampling_seed=None(始终随机)"
        )

    # 采样层始终随机: SamplingParams.seed 永远为 None。
    # (--seed 只作用于引擎层, 见 build_llm; 不再做 per-prompt seed。)
    sampling = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=args.top_k,
        presence_penalty=args.presence_penalty,
        repetition_penalty=args.repetition_penalty,
        max_tokens=max_tokens,
        n=args.num_samples,
        seed=None,
    )

    start_time = time.time()
    processed = correct = 0
    total = len(records)
    total_batches = (total + args.batch_size - 1) // args.batch_size

    progress = tqdm(
        chunk_records(records, args.batch_size),
        total=total_batches,
        desc=label,
        unit="batch",
    )

    batch_offset = 0
    for batch_records in progress:
        batch_prompts = prompts[batch_offset : batch_offset + len(batch_records)]
        batch_offset += len(batch_records)

        if use_chat_format:
            formatted = format_prompts(
                batch_prompts,
                prompt_format=args.prompt_format,
                tokenizer=tokenizer,
                system_prompt=args.system_prompt,
                enable_thinking=args.enable_thinking,
            )
        else:
            formatted = batch_prompts

        outputs = llm.generate(formatted, sampling)

        for record, req_output in zip(batch_records, outputs):
            row, any_correct = score_samples(
                evaluator,
                record,
                req_output.outputs,
                output_field=args.output_field,
                final_result_field=args.final_result_field,
                no_eval=args.no_eval,
                timeout=args.per_sample_timeout,
            )
            if not args.no_eval and any_correct:
                correct += 1
            write_jsonl_record(output_path, row)
            processed += 1

        acc = correct / processed if processed and not args.no_eval else 0.0
        progress.set_postfix(
            records=f"{processed}/{total}",
            accuracy=f"{acc:.2%}" if not args.no_eval else "n/a",
        )

    elapsed = time.time() - start_time
    accuracy = correct / processed if processed and not args.no_eval else 0.0

    summary_fields: Dict[str, Any] = {
        "model": args.model,
        "data": data,
        "dataset": label,
        "output_file": str(output_path),
        "processed": processed,
        "correct": correct,
        "accuracy": accuracy,
        "pass_at_k": args.num_samples,
        "elapsed_seconds": elapsed,
        "max_tokens": max_tokens,
        "residual_alpha": args.alpha,
        "residual_top_k": args.residual_top_k,
        "baseline": args.baseline,
        "inject_phase": args.inject_phase,
        "enable_thinking": args.enable_thinking,
        "inject_layer": args.inject_layer,
        "batch_size": args.batch_size,
        "num_samples": args.num_samples,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": args.top_k,
        "presence_penalty": args.presence_penalty,
        "repetition_penalty": args.repetition_penalty,
        "engine_seed": args.seed,      # --seed 仅作用于引擎层
        "sampling_seed": None,         # 采样层始终随机
    }
    if evaluator is not None:
        summary_fields["evaluator"] = evaluator.eval_name
        summary_fields["dataset_name"] = eval_key
    write_summary(summary_path, **summary_fields)

    print(f"[{label}] processed {processed} in {elapsed:.2f}s", end="")
    if not args.no_eval:
        print(f" | pass@{args.num_samples} {correct}/{processed} = {accuracy:.2%}", end="")
    print(f" | output {output_path}")

    return {
        "processed": processed,
        "correct": correct,
        "accuracy": accuracy,
        "pass_at_k": args.num_samples,
        "elapsed_seconds": elapsed,
        "output_file": str(output_path),
    }


def derive_paths(output_file: str, label: str, multi: bool) -> Tuple[Path, Path]:
    """单数据集沿用 --output-file; 多数据集时按 label 在同目录下分文件。"""
    base = Path(output_file)
    if base.suffix.lower() != ".jsonl":
        raise ValueError("Currently only .jsonl output is supported.")
    if not multi:
        return base, base.with_suffix(".summary.json")
    out = base.parent / f"{label}.jsonl"
    return out, out.with_suffix(".summary.json")


# ---------------------------------------------------------------------------
# 主循环 (移植自 run_evals: 多数据集 + 每数据集独立引擎 + 汇总)
# ---------------------------------------------------------------------------
def main() -> None:
    args = build_parser().parse_args()

    if args.batch_size <= 0:
        raise ValueError("--batch-size must be > 0")
    if args.num_samples <= 0:
        raise ValueError("--num-samples must be > 0")

    if (
        not args.baseline
        and args.plugin_mode
        and args.inject_phase == "think"
        and (args.think_start_id is None or args.think_end_id is None)
    ):
        raise ValueError(
            "plugin 模式无法从 tokenizer 解析 think 边界, "
            "请显式提供 --think-start-id 与 --think-end-id。"
        )

    setup_determinism(args.deterministic, args.cuda_launch_blocking)

    datasets = args.data
    multi = len(datasets) > 1
    if multi and args.dataset_name:
        print("[warn] --dataset-name 在多数据集模式下被忽略 (无法一一对应)。")

    all_results: Dict[str, Dict[str, Any]] = {}
    llm = tokenizer = None

    try:
        for data in datasets:
            label = Path(data).stem
            dataset_name = args.dataset_name if not multi else None
            output_path, summary_path = derive_paths(args.output_file, label, multi)
            if not multi and args.summary_file:   # 单数据集时尊重显式 --summary-file
                summary_path = Path(args.summary_file)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            # 引擎管理:重建 or 复用
            if llm is None or args.rebuild_engine_per_dataset:
                if llm is not None:
                    cleanup_llm(llm)
                    llm = None
                print(f"=== [{label}] building vLLM engine ===")
                llm, tokenizer = build_llm(args)

            all_results[label] = run_one_dataset(
                llm,
                tokenizer,
                args,
                data=data,
                label=label,
                output_path=output_path,
                summary_path=summary_path,
                dataset_name=dataset_name,
            )
    finally:
        if llm is not None:
            cleanup_llm(llm)

    # 多数据集时额外写一个总汇总
    if multi:
        agg_path = Path(args.output_file).parent / "summary_all.json"
        write_summary(agg_path, model=args.model, datasets=all_results)
        print(f"\n=== Summary ({len(all_results)} datasets, pass@{args.num_samples}) ===")
        for label, res in all_results.items():
            acc = res.get("accuracy", 0.0)
            print(f"  {label}: acc={acc:.2%}  processed={res.get('processed', 0)}")
        print(f"Aggregate summary -> {agg_path}")


if __name__ == "__main__":
    main()
