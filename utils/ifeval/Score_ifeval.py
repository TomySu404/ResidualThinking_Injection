#!/usr/bin/env python3
"""
离线 IFEval 打分脚本（参数写死在脚本里，直接 python score_ifeval.py 运行）。

模型已把回答跑出来存成 jsonl，本脚本直接读取并计算 IFEval 四个指标，
不需要模型，也不需要 base_evaluator。

jsonl 每行需要：instruction_id_list / kwargs / 模型回答（final_result 等）/ prompt(可选)
"""
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# ===========================================================================
# CONFIG —— 改这里就行
# ===========================================================================
INPUT_PATH = "./output/ifeval/qwen3.5-27b/batch_20260605_105346/batch_output.jsonl"                       # 模型结果 jsonl 路径
INSTRUCTIONS_PATH = "./utils/ifeval/ifeval_instructions.py"  # 第一份校验代码的 .py 路径
OUTPUT_PATH = "./output/ifeval/qwen3.5-27b/batch_20260605_105346/scored.jsonl"                        # 逐条结果输出；不需要则设为 None
RESPONSE_KEY = None     # 回答字段名；None=自动按下面 DEFAULT_RESPONSE_KEYS 顺序找
# ===========================================================================

DEFAULT_RESPONSE_KEYS = ["final_result", "model_output", "response", "output", "completion"]


def load_verifier(module_path: str) -> Callable:
    p = Path(module_path)
    if not p.exists():
        sys.exit(f"[error] instructions module not found: {p}")
    spec = importlib.util.spec_from_file_location("ifeval_instructions", str(p))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    if not hasattr(mod, "verify_all_instructions"):
        sys.exit("[error] 模块里没有 verify_all_instructions 函数。")
    return mod.verify_all_instructions


def get_response(sample: Dict[str, Any]) -> Optional[str]:
    if RESPONSE_KEY:
        return sample.get(RESPONSE_KEY)
    for k in DEFAULT_RESPONSE_KEYS:
        v = sample.get(k)
        if isinstance(v, str) and v.strip():
            return v
    return None


def get_instructions(sample: Dict[str, Any]) -> Tuple[List[str], List[Dict[str, Any]]]:
    inst_ids = sample.get("instruction_id_list") or []
    kwargs_list = sample.get("kwargs") or [{} for _ in inst_ids]
    kwargs_list = [(kw or {}) for kw in kwargs_list]
    if len(kwargs_list) < len(inst_ids):
        kwargs_list += [{}] * (len(inst_ids) - len(kwargs_list))
    return inst_ids, kwargs_list


def build_loose_variants(response: str) -> List[str]:
    r = response.split("\n")
    remove_first = "\n".join(r[1:]).strip()
    remove_last = "\n".join(r[:-1]).strip()
    remove_both = "\n".join(r[1:-1]).strip()
    rev = response.replace("*", "")
    return [
        response, rev,
        remove_first, remove_last, remove_both,
        remove_first.replace("*", ""), remove_last.replace("*", ""), remove_both.replace("*", ""),
    ]


def loose_results(verify_all, response, inst_ids, kwargs_list) -> List[bool]:
    n = len(inst_ids)
    followed = [False] * n
    for variant in build_loose_variants(response):
        _, res = verify_all(variant, inst_ids, kwargs_list)
        for i in range(n):
            if i < len(res) and res[i]:
                followed[i] = True
    return followed


def main() -> None:
    verify_all = load_verifier(INSTRUCTIONS_PATH)

    n_prompts = prompt_strict_ok = prompt_loose_ok = 0
    inst_total = inst_strict_ok = inst_loose_ok = 0
    by_type = defaultdict(lambda: [0, 0])
    missing_response = 0

    out_f = open(OUTPUT_PATH, "w", encoding="utf-8") if OUTPUT_PATH else None

    with Path(INPUT_PATH).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            sample = json.loads(line)
            inst_ids, kwargs_list = get_instructions(sample)
            if not inst_ids:
                continue
            n_prompts += 1

            response = get_response(sample)
            if response is None:
                missing_response += 1
                strict = [False] * len(inst_ids)
                loose = [False] * len(inst_ids)
            else:
                _, strict = verify_all(response, inst_ids, kwargs_list)
                loose = loose_results(verify_all, response, inst_ids, kwargs_list)

            if all(strict):
                prompt_strict_ok += 1
            if all(loose):
                prompt_loose_ok += 1
            inst_total += len(inst_ids)
            inst_strict_ok += sum(strict)
            inst_loose_ok += sum(loose)
            for iid, ok in zip(inst_ids, strict):
                by_type[iid][1] += 1
                by_type[iid][0] += int(ok)

            if out_f:
                out_f.write(json.dumps({
                    "key": sample.get("key"),
                    "prompt": sample.get("prompt"),
                    "instruction_id_list": inst_ids,
                    "follow_strict": strict,
                    "follow_loose": loose,
                    "prompt_strict_correct": all(strict),
                    "prompt_loose_correct": all(loose),
                }, ensure_ascii=False) + "\n")

    if out_f:
        out_f.close()

    if n_prompts == 0:
        sys.exit("[error] 没有可评测的样本（缺 instruction_id_list？）")

    def pct(a, b):
        return 100.0 * a / b if b else 0.0

    print(f"\nSamples: {n_prompts}  Instructions: {inst_total}", end="")
    if missing_response:
        print(f"  (缺回答判错: {missing_response})", end="")
    print("\n" + "-" * 52)
    print(f"  prompt-level   strict : {pct(prompt_strict_ok, n_prompts):6.2f}%  ({prompt_strict_ok}/{n_prompts})")
    print(f"  prompt-level   loose  : {pct(prompt_loose_ok, n_prompts):6.2f}%  ({prompt_loose_ok}/{n_prompts})")
    print(f"  instruction    strict : {pct(inst_strict_ok, inst_total):6.2f}%  ({inst_strict_ok}/{inst_total})")
    print(f"  instruction    loose  : {pct(inst_loose_ok, inst_total):6.2f}%  ({inst_loose_ok}/{inst_total})")
    print("-" * 52)
    print("  by instruction type (strict):")
    for iid in sorted(by_type):
        c, t = by_type[iid]
        print(f"    {iid:<45} {pct(c, t):6.2f}%  ({c}/{t})")
    if OUTPUT_PATH:
        print(f"\nPer-sample results -> {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
