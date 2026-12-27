"""按 DATASET_NAME 解析 utils 中的评测器。"""
from __future__ import annotations

from typing import Any, Dict, Optional, Type

from utils.base_evaluator import BaseCodeEvaluator, BaseMathEvaluator

# 别名 -> 评测器类 (懒加载，避免未用到的依赖拖慢启动)
_EVALUATOR_REGISTRY: Dict[str, str] = {
    "aime": "utils.aime.eval:Aime23_25Evaluator",
    "aime2025": "utils.aime.eval:Aime23_25Evaluator",
    "aime2325": "utils.aime.eval:Aime23_25Evaluator",
    "aime23_25": "utils.aime.eval:Aime23_25Evaluator",
    "aime23-25": "utils.aime.eval:Aime23_25Evaluator",
    "math500": "utils.math500.eval:Math500Evaluator",
    "minerva": "utils.minerva.eval:MinervaEvaluator",
    "mbpp": "utils.mbpp.eval:MBPPEvaluator",
    "humaneval": "utils.humaneval.eval:HumanEvalEvaluator",
    "livecodebench": "utils.livecodebench.eval:LiveCodeBenchEvaluator",
    # --- IFEval（指令遵循）---
    # IFEval 复用 BaseCodeEvaluator 的 generate/评测主循环，因此 is_code_evaluator()
    # 对它会返回 True；如需区别对待，用下面的 is_ifeval_evaluator()。
    "ifeval": "utils.ifeval.eval:IFEvalEvaluator",
    "if_eval": "utils.ifeval.eval:IFEvalEvaluator",
    "if-eval": "utils.ifeval.eval:IFEvalEvaluator",
    "instruction_following": "utils.ifeval.eval:IFEvalEvaluator",
}


def _import_class(dotted: str) -> Type[Any]:
    module_path, _, class_name = dotted.partition(":")
    import importlib

    mod = importlib.import_module(module_path)
    return getattr(mod, class_name)


def resolve_evaluator_name(name: Optional[str]) -> Optional[str]:
    if not name:
        return None
    key = name.strip().lower()
    return key if key in _EVALUATOR_REGISTRY else None


def get_evaluator(dataset_name: Optional[str]) -> Optional[Any]:
    """根据数据集名称返回评测器实例；未知名称返回 None。"""
    key = resolve_evaluator_name(dataset_name)
    if key is None:
        return None
    cls = _import_class(_EVALUATOR_REGISTRY[key])
    return cls()


def is_math_evaluator(evaluator: Any) -> bool:
    return isinstance(evaluator, BaseMathEvaluator)


def is_code_evaluator(evaluator: Any) -> bool:
    return isinstance(evaluator, BaseCodeEvaluator)


def is_ifeval_evaluator(evaluator: Any) -> bool:
    """IFEval 专用判断：它虽是 BaseCodeEvaluator 子类，但语义是指令遵循。

    用 eval_name 判断，避免为此 import IFEvalEvaluator（保持懒加载）。
    下游若想拿 strict/loose × prompt/instruction 四项指标，可在 is_ifeval_evaluator
    为真时走 return_details=True 再调 evaluator.summarize(details)。
    """
    return getattr(evaluator, "eval_name", None) == "IFEval"
