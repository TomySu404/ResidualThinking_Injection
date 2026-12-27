#!/usr/bin/env python3
from typing import Any, Dict, List, Optional, Tuple

import torch

from utils.base_evaluator import BaseMathEvaluator

# 第一份文件里的校验模块。请把它保存到 sources/ 下，
# 并按实际文件名调整这里的导入路径。
from .ifeval_instructions import verify_all_instructions

# IFEval 官方做法是不加 system prompt，直接把 prompt 作为 user 消息喂给模型。
# 如确有需要可以填写，但注意 system prompt 可能与样本里的指令冲突（如“全部大写”等）。
IFEVAL_SYSTEM_PROMPT: Optional[str] = None


class IFEvalEvaluator(BaseMathEvaluator):
    """
    IFEval: 每条样本带一个 prompt 和一组可验证指令
    (instruction_id_list + kwargs)。这里把 is_correct 定义为
    “所有指令都满足”，因此 evaluate() 返回的 accuracy 即
    prompt-level strict accuracy（IFEval 的主指标）。
    """

    eval_name = "IFEval"
    # 指令校验都是 regex/计数，很轻；10s 足够。
    per_sample_timeout: float = 10.0

    system_prompt: Optional[str] = IFEVAL_SYSTEM_PROMPT

    def get_question_key(self) -> str:
        return "prompt"

    def get_ground_truth_key(self) -> str:
        # IFEval 没有“标准答案”字符串；这里指向指令列表，
        # 只是为了在 detail record 里能展示出来，不参与判分。
        return "instruction_id_list"

    def build_prompt(
        self, tokenizer, question: str, *, enable_thinking: bool = False
    ) -> str:
        messages = []
        if self.system_prompt:
            messages.append({"role": "system", "content": self.system_prompt})
        messages.append({"role": "user", "content": question})
        kwargs = {"tokenize": False, "add_generation_prompt": True}
        try:
            rendered = tokenizer.apply_chat_template(
                messages, enable_thinking=enable_thinking, **kwargs
            )
        except TypeError:
            rendered = tokenizer.apply_chat_template(messages, **kwargs)
        return rendered if isinstance(rendered, str) else str(rendered)

    @staticmethod
    def _strip_thinking(completion: str) -> str:
        """IFEval 对正文做格式/字数等约束；思维链须剔除后再校验。"""
        if not completion:
            return ""
        if "</think>" in completion:
            return completion.split("</think>")[-1].strip()
        if "<think>" in completion:
            return completion.split("<think>")[0].strip()
        return completion.strip()

    def extract_answer(self, completion: str) -> Optional[str]:
        if completion is None:
            return None
        return self._strip_thinking(completion)

    def extract_ground_truth(self, sample: Dict[str, Any]) -> Optional[str]:
        # 不用于判分；指令信息直接从 sample 取。
        return None

    def _instructions(
        self, sample: Dict[str, Any]
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        inst_ids = sample.get("instruction_id_list") or []
        kwargs_list = sample.get("kwargs") or [{} for _ in inst_ids]
        # 把 None 条目和长度不齐都修成 dict，避免 verify_all_instructions 里 .items() 报错。
        kwargs_list = [(kw or {}) for kw in kwargs_list]
        if len(kwargs_list) < len(inst_ids):
            kwargs_list = kwargs_list + [{}] * (len(inst_ids) - len(kwargs_list))
        return inst_ids, kwargs_list

    def is_correct(
        self,
        prediction: Optional[str],
        ground_truth: Optional[str],
        sample: Dict[str, Any],
    ) -> bool:
        if prediction is None:
            return False
        inst_ids, kwargs_list = self._instructions(sample)
        if not inst_ids:
            return False
        all_satisfied, _ = verify_all_instructions(prediction, inst_ids, kwargs_list)
        return all_satisfied

    def get_detail_record(
        self,
        sample: Dict[str, Any],
        completion: str,
        prediction: Optional[str],
        ground_truth: Optional[str],
        is_correct: bool,
    ) -> Dict[str, Any]:
        inst_ids, kwargs_list = self._instructions(sample)
        if prediction is None:
            per_instruction = [False] * len(inst_ids)
        else:
            _, per_instruction = verify_all_instructions(
                prediction, inst_ids, kwargs_list
            )
        return {
            "prompt": self.get_question(sample),
            "instruction_id_list": inst_ids,
            "completion": completion,
            # 每条指令是否满足，便于离线再算 instruction-level / loose 指标
            "follow_instruction_list": per_instruction,
            "prompt_strict_correct": is_correct,
            "instruction_num": len(inst_ids),
            "instruction_correct_num": int(sum(per_instruction)),
        }


def evaluate_ifeval_accuracy(
    model,
    tokenizer,
    test_path: str,
    device: Optional[torch.device],
    batch_size: int = 1,
    max_new_tokens: int = 1024,
    return_details: bool = False,
    save_results_path: Optional[str] = None,
):
    """Convenience entry point: run IFEval via the base evaluator.

    返回 prompt-level strict accuracy（或 (accuracy, details)）。
    """
    return IFEvalEvaluator().evaluate(
        model=model,
        tokenizer=tokenizer,
        test_path=test_path,
        device=device,
        batch_size=batch_size,
        max_new_tokens=max_new_tokens,
        return_details=return_details,
        save_results_path=save_results_path,
    )
