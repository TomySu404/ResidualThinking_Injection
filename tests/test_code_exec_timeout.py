"""HumanEval / MBPP 子进程评测超时。"""
import time

from utils.humaneval.eval import HumanEvalEvaluator  # noqa: uses utils.timeout subprocess kill

def _load_task(task_id: str) -> dict:
    return {
        "task_id": task_id,
        "prompt": "def square(n):\n",
        "entry_point": "square",
        "canonical_solution": "    return n * n\n",
        "test": "def check(candidate):\n    assert candidate(3) == 9\n",
    }


def test_humaneval_timeout_kills_infinite_loop():
    ev = HumanEvalEvaluator(timeout=2.0)
    item = _load_task("square")
    bad = item["prompt"] + "\n    while True:\n        pass\n"
    t0 = time.time()
    assert ev.is_correct(bad, item) is False
    assert time.time() - t0 < 5.0


def test_humaneval_canonical_passes():
    ev = HumanEvalEvaluator(timeout=10.0)
    item = _load_task("square")
    good = item["prompt"] + item["canonical_solution"]
    assert ev.is_correct(good, item) is True
