"""GPUModelRunner 补丁: 每步前向前发布 batch 布局。

VERSION SEAM
============
这是唯一与 vLLM 内部 API 耦合的文件。升级 vLLM 后若报 AttributeError / ImportError,
通常只需改这里三处:
  1) GPUModelRunner 的导入路径
  2) self.input_batch.req_ids / .num_reqs 的取法
  3) scheduler_output.num_scheduled_tokens 的取法
目标: vLLM V1 引擎 (约 0.8 ~ 0.11)。
"""
from __future__ import annotations

from .runtime import BATCH_CTX, BatchLayout

_PATCHED = False


def patch_runner() -> None:
    global _PATCHED
    if _PATCHED:
        return

    from vllm.v1.worker.gpu_model_runner import GPUModelRunner  # SEAM 1

    orig_execute = GPUModelRunner.execute_model

    def patched_execute(self, scheduler_output, *args, **kwargs):
        try:
            num_reqs = self.input_batch.num_reqs                 # SEAM 2
            raw_ids = self.input_batch.req_ids[:num_reqs]
            req_ids = [r for r in raw_ids if r is not None]
            nst = scheduler_output.num_scheduled_tokens          # SEAM 3
            num_scheduled = [int(nst[r]) for r in req_ids]
            # print("[patch] req_ids=", req_ids, "num_scheduled=", num_scheduled)  # ← 加这行
            BATCH_CTX.set(BatchLayout(req_ids=req_ids, num_scheduled=num_scheduled))
        except Exception:
            BATCH_CTX.set(None)   # 获取失败则退化为不注入, 不影响推理
        try:
            return orig_execute(self, scheduler_output, *args, **kwargs)
        finally:
            BATCH_CTX.set(None)

    GPUModelRunner.execute_model = patched_execute
    _PATCHED = True
