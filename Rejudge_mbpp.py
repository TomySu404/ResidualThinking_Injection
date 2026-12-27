#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对模型输出的 jsonl 结果重新判题(清洗 <think> 推理标签后重判)。

直接改下面这几个变量即可运行:python Rejudge_mbpp.py output/batch_output.jsonl
"""

import importlib.util
import json
import re
import sys
from pathlib import Path

# ============================================================================
# 参数:直接改这里
# ============================================================================
INPUT_PATH = sys.argv[1] if len(sys.argv) > 1 else "output/batch_output.jsonl"
OUTPUT_PATH = str(Path(INPUT_PATH).with_name("results_rejudged.jsonl"))
EVAL_MODULE = str(Path(__file__).resolve().parent / "utils/mbpp/eval.py")
FIELD = "final_result"                  # 用于重判的字段(缺失时回退到 model_output)
# ============================================================================


def load_evaluator(eval_module_path: str):
    """动态加载并实例化 MBPPEvaluator。

    会把该文件所在目录及上一级目录加入 sys.path,
    以便其中的 from utils.base_evaluator import ... 能正常解析。
    """
    p = Path(eval_module_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"找不到评测器文件: {p}")
    for extra in (str(p.parent), str(p.parent.parent)):
        if extra not in sys.path:
            sys.path.insert(0, extra)
    spec = importlib.util.spec_from_file_location("mbpp_evaluator_loaded", str(p))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "MBPPEvaluator"):
        raise AttributeError(f"{p} 中没有找到 MBPPEvaluator 类")
    return module.MBPPEvaluator()


THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def strip_reasoning(text) -> str:
    """剥离 <think>...</think>,返回模型真正的答案部分。"""
    if text is None:
        return ""
    if not isinstance(text, str):
        text = str(text)
    # 取最后一个 </think> 之后的内容(最常见情况)
    last = None
    for m in re.finditer(r"</think>", text, re.IGNORECASE):
        last = m
    if last is not None:
        text = text[last.end():]
    # 清掉残留的成对块与零散标签
    text = THINK_BLOCK.sub("", text)
    text = re.sub(r"</?think>", "", text, flags=re.IGNORECASE)
    return text.strip()


def read_jsonl(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                items.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[警告] 第 {ln} 行无法解析为 JSON, 已跳过: {e}", file=sys.stderr)
    return items


def main():
    evaluator = load_evaluator(EVAL_MODULE)
    items = read_jsonl(INPUT_PATH)

    total = len(items)
    correct = 0
    flipped_true = 0   # 原本 False -> 现在 True
    flipped_false = 0  # 原本 True  -> 现在 False

    for item in items:
        raw = item.get(FIELD)
        if raw is None:
            raw = item.get("model_output")

        cleaned = strip_reasoning(raw)
        code = evaluator.extract_code_block(cleaned)
        ok = bool(evaluator.is_correct(code, item))

        old = item.get("is_correct")
        if old is True and not ok:
            flipped_false += 1
        elif old is False and ok:
            flipped_true += 1

        if old is not None:
            item["is_correct_original"] = old
        item["cleaned_output"] = cleaned
        item["extracted_code"] = code
        item["is_correct"] = ok

        if ok:
            correct += 1

    out_path = Path(OUTPUT_PATH)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    acc = (correct / total * 100) if total else 0.0
    print("=" * 56)
    print(f"总样本数        : {total}")
    print(f"重新判定为正确  : {correct}")
    print(f"重新判定准确率  : {acc:.2f}%")
    print(f"由 False -> True: {flipped_true}  (因清洗 think 标签被纠正)")
    print(f"由 True -> False: {flipped_false}")
    print(f"输出文件        : {out_path.resolve()}")
    print("=" * 56)


if __name__ == "__main__":
    main()
