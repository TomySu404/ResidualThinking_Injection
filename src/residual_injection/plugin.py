"""vLLM 插件入口点 (多进程模式)。

通过 pyproject.toml 的 [project.entry-points."vllm.general_plugins"] 注册。
vLLM 启动时会在 *每个* 进程 (包括引擎子进程) 自动调用 register(), 因此即便
开启 V1 多进程也能生效。配置通过环境变量传入 (见 config.py)。

register() 必须可重入 (可能被多次调用)。
"""
from __future__ import annotations


def register() -> None:
    from .config import load_from_env
    from .model import register_residual_models
    from .patch import patch_runner

    load_from_env()
    register_residual_models()
    patch_runner()
