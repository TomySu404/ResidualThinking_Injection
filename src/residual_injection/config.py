"""注入配置。

支持两种来源:
  - 编程式: enable_residual_injection(alpha=..., top_k=...) (单进程模式)
  - 环境变量: 插件/多进程模式下子进程读取
      RESIDUAL_INJECTION_ALPHA   (float, 默认 1.0)
      RESIDUAL_INJECTION_TOP_K   (int,   默认 8)
      RESIDUAL_INJECTION_ENABLED (0/1,   默认 1)
"""
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class InjectionConfig:
    alpha: float = 1.0      # 全局基础注入强度系数 α
    top_k: int = 8          # Top-K
    enabled: bool = True
    inject_phase: str = "all"            # "all"=全部生成阶段; "think"=仅思考阶段
    think_start_id: int | None = None    # <think> 的 token id (think 模式用)
    think_end_id: int | None = None      # </think> 的 token id (think 模式用)
    inject_layer: int = -1               # 注入层: -1=所有层; 0=第一层; k=第 k 层 (0 起始)
    inject_mode: str = "delta"           # "delta"=真实Δ; "random_noise"=等范数随机向量


# 全局唯一配置实例 (模型由 vLLM 内部构造, 无法直接传参, 故用模块级配置)
CONFIG = InjectionConfig()


def load_from_env() -> None:
    """从环境变量更新 CONFIG (仅覆盖显式设置过的项)。"""
    if "RESIDUAL_INJECTION_ALPHA" in os.environ:
        CONFIG.alpha = float(os.environ["RESIDUAL_INJECTION_ALPHA"])
    if "RESIDUAL_INJECTION_TOP_K" in os.environ:
        CONFIG.top_k = int(os.environ["RESIDUAL_INJECTION_TOP_K"])
    if "RESIDUAL_INJECTION_ENABLED" in os.environ:
        CONFIG.enabled = os.environ["RESIDUAL_INJECTION_ENABLED"] not in ("0", "false", "False")
    if "RESIDUAL_INJECTION_PHASE" in os.environ:
        CONFIG.inject_phase = os.environ["RESIDUAL_INJECTION_PHASE"]
    if "RESIDUAL_INJECTION_THINK_START_ID" in os.environ:
        CONFIG.think_start_id = int(os.environ["RESIDUAL_INJECTION_THINK_START_ID"])
    if "RESIDUAL_INJECTION_THINK_END_ID" in os.environ:
        CONFIG.think_end_id = int(os.environ["RESIDUAL_INJECTION_THINK_END_ID"])
    if "RESIDUAL_INJECTION_LAYER" in os.environ:
        CONFIG.inject_layer = int(os.environ["RESIDUAL_INJECTION_LAYER"])
    if "RESIDUAL_INJECTION_MODE" in os.environ:
        CONFIG.inject_mode = os.environ["RESIDUAL_INJECTION_MODE"]


def set_config(alpha: float | None = None, top_k: int | None = None,
               enabled: bool | None = None, inject_phase: str | None = None,
               think_start_id: int | None = None,
               think_end_id: int | None = None,
               inject_layer: int | None = None,
               inject_mode: str | None = None) -> None:
    if alpha is not None:
        CONFIG.alpha = alpha
    if top_k is not None:
        CONFIG.top_k = top_k
    if enabled is not None:
        CONFIG.enabled = enabled
    if inject_phase is not None:
        CONFIG.inject_phase = inject_phase
    if think_start_id is not None:
        CONFIG.think_start_id = think_start_id
    if think_end_id is not None:
        CONFIG.think_end_id = think_end_id
    if inject_layer is not None:
        CONFIG.inject_layer = inject_layer
    if inject_mode is not None:
        CONFIG.inject_mode = inject_mode
