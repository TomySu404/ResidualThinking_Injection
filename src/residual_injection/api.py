"""单进程模式入口: 在 import vllm / 构造 LLM 之前调用一次。"""
from __future__ import annotations

import os

from .config import set_config


def enable_residual_injection(alpha: float = 1.0, top_k: int = 8,
                              force_single_process: bool = True) -> None:
    """
    最简单的启用方式 (不需要 pip install 本包)。

    force_single_process=True 会设置 VLLM_ENABLE_V1_MULTIPROCESSING=0, 让引擎与当前
    进程同处一进程, 从而注册与 monkeypatch 一定生效。
    若已用 pip 安装本包(走插件入口), 则无需调用本函数, 用环境变量配置即可。
    """
    set_config(alpha=alpha, top_k=top_k, enabled=True)

    if force_single_process:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

    from .model import register_residual_models
    from .patch import patch_runner

    register_residual_models()
    patch_runner()
