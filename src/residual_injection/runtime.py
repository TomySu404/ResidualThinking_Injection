"""注入运行时: batch 布局上下文 + per-request Δ 维护。"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from .config import InjectionConfig


# ----------------------------------------------------------------------------
# 每一步的 batch 布局 (由 patch.py 在 forward 之前发布)
# ----------------------------------------------------------------------------
@dataclass
class BatchLayout:
    req_ids: List[str]          # 当前 batch 中请求的顺序 (与扁平 token 布局一致)
    num_scheduled: List[int]    # 每个请求本步被调度的 token 数


class _BatchContext:
    """线程局部存放当前步的 batch 布局。"""
    def __init__(self):
        self._local = threading.local()

    def set(self, layout: Optional[BatchLayout]):
        self._local.value = layout

    def get(self) -> Optional[BatchLayout]:
        return getattr(self._local, "value", None)


BATCH_CTX = _BatchContext()


# ----------------------------------------------------------------------------
# 注入运行时
# ----------------------------------------------------------------------------
class InjectionRuntime:
    def __init__(self, causal_lm: torch.nn.Module, config: InjectionConfig):
        self.lm = causal_lm                 # LlamaForCausalLM 实例
        self.config = config
        self.deltas: Dict[str, torch.Tensor] = {}   # req_id -> Δ [D]
        self.in_think: Dict[str, bool] = {}         # req_id -> 是否处于 <think>...</think> 内

    @property
    def embed_weight(self) -> torch.Tensor:
        w = getattr(self, "_embed_w_cache", None)
        if w is not None:
            return w
        lm = self.lm
        # 1) dense 旧路径 (Llama/Qwen3)
        w = getattr(getattr(getattr(lm, "model", None), "embed_tokens", None), "weight", None)
        # 2) 通用接口 (多模态/混合架构, embed 在 language_model 下)
        if w is None:
            try:
                w = getattr(lm.get_input_embeddings(), "weight", None)
            except Exception:
                w = None
        # # 3) 兜底: 扫 VocabParallelEmbedding
        # if w is None:
        #     from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
        #     for _, m in lm.named_modules():
        #         if isinstance(m, VocabParallelEmbedding) and getattr(m, "weight", None) is not None:
        #             w = m.weight
        #             break

        # 3) 兜底: 扫 VocabParallelEmbedding, 但排除 lm_head (ParallelLMHead 是其子类),
        #    并优先取名字含 "embed" 的输入 embedding, 避免 ChatGLM 把 output_layer 选错。
        if w is None:
            from vllm.model_executor.layers.vocab_parallel_embedding import (
                VocabParallelEmbedding, ParallelLMHead,
            )
            cand = None
            for name, m in lm.named_modules():
                if isinstance(m, ParallelLMHead):
                    continue
                if isinstance(m, VocabParallelEmbedding) and getattr(m, "weight", None) is not None:
                    if "embed" in name.lower():
                        w = m.weight
                        break
                    cand = cand or m
            if w is None and cand is not None:
                w = cand.weight
        if w is None:
            raise RuntimeError("InjectionRuntime: 无法定位 token embedding 权重")
        self._embed_w_cache = w
        return w

    # ---- 解析需要注入的层索引 (在模型构造时调用一次) -----------------------
    def resolve_inject_layers(self, num_layers: int) -> Optional[set]:
        """
        返回需要注入的层索引集合; None 表示所有层。
          inject_layer == -1 -> None (所有层)
          inject_layer == k  -> {k}  (仅第 k 层, 0 起始)
          越界或非法           -> set() (不注入任何层)
        """
        spec = self.config.inject_layer
        if spec is None or spec == -1:
            return None
        if spec < -1 or spec >= num_layers:
            return set()
        return {spec}

    # ---- forward 之前: 根据本步输入 token 更新 think 状态 -------------------
    def observe_input_tokens(self, input_ids: Optional[torch.Tensor]) -> None:
        """
        仅在 inject_phase == "think" 时生效。
        依据本步喂入的 token (即上一步已生成的 token) 维护每个请求是否处于
        <think>...</think> 区间内, 供 build_inject_tensor 决定是否注入。
        """
        if not self.config.enabled or self.config.inject_phase != "think":
            return
        if input_ids is None:
            return
        layout = BATCH_CTX.get()
        # print("[obs] layout is None?", layout is None)   # ← 加这行
        if layout is None:
            return
        if layout is None:
            return
        if input_ids.dim() != 1 or input_ids.shape[0] != sum(layout.num_scheduled):
            return

        start_id = self.config.think_start_id
        end_id = self.config.think_end_id

            # ↓↓↓ 加在这里 ↓↓↓
        if max(layout.num_scheduled) > 1:   # 只在含 prefill 的步打印, 避免解码逐 token 刷屏
            print("[think-check] start_id=", start_id,
                  "in prompt?", bool((input_ids == start_id).any()) if start_id is not None else None)
        # ↑↑↑ 加在这里 ↑↑↑

        # prefill (n>1) 视为新序列的起点 -> 重置状态; 未见过的 req 默认在 think 之外。
        # 这样即便 vLLM 在不同 generate() 调用间复用 req_id, 也不会带入上一个请求的状态。
        for req_id, n in zip(layout.req_ids, layout.num_scheduled):
            if n > 1 or req_id not in self.in_think:
                self.in_think[req_id] = False

        if start_id is None and end_id is None:
            return

        # 快路径: 本步不含任何边界 token, 状态不变 (一次 GPU 归约, 避免逐 token 拷贝)
        mask = None
        if start_id is not None:
            mask = input_ids == start_id
        if end_id is not None:
            m2 = input_ids == end_id
            mask = m2 if mask is None else (mask | m2)
        if mask is None or not bool(mask.any()):
            return

        ids_cpu = input_ids.tolist()
        offset = 0
        for req_id, n in zip(layout.req_ids, layout.num_scheduled):
            state = self.in_think.get(req_id, False)
            for tok in ids_cpu[offset:offset + n]:
                if start_id is not None and tok == start_id:
                    state = True
                elif end_id is not None and tok == end_id:
                    state = False
            self.in_think[req_id] = state
            offset += n
        # ↓ 临时调试: 看最终状态
        if max(layout.num_scheduled) > 1:
            print("[think-check] in_think after prefill =", dict(self.in_think))

    # ---- forward: 构造 [num_tokens, D] 注入张量 (已乘 α) ---------------------
    def build_inject_tensor(self, num_tokens, hidden_size, device, dtype):
        out = torch.zeros((num_tokens, hidden_size), device=device, dtype=dtype)
        if not self.config.enabled:
            return out

        layout = BATCH_CTX.get()
        if layout is None:
            return out

        if sum(layout.num_scheduled) != num_tokens:
            return out

        # think_only = self.config.inject_phase == "think"

        # offset = 0
        # for req_id, n in zip(layout.req_ids, layout.num_scheduled):
        #     if n == 1 and req_id in self.deltas:
        #         if (not think_only) or self.in_think.get(req_id, False):
        #             out[offset] = self.deltas[req_id].to(device=device, dtype=dtype)
        #     offset += n'
        think_only = self.config.inject_phase == "think"
        offset = 0
        n_inj = 0                                              # debug
        for req_id, n in zip(layout.req_ids, layout.num_scheduled):
            if n == 1 and req_id in self.deltas:
                if (not think_only) or self.in_think.get(req_id, False):
                    out[offset] = self.deltas[req_id].to(device=device, dtype=dtype)
                    n_inj += 1                                 # debug
            offset += n
        # # debug: 只在 in_think 翻 True 或真注入时打印
        # if think_only and (n_inj or any(self.in_think.values())):
        #     print(f"[inject] injected={n_inj} in_think={dict(self.in_think)} "
        #           f"have_deltas={list(self.deltas)}")

        if self.config.alpha != 1.0:
            out.mul_(self.config.alpha)
        return out

    # ---- compute_logits: 用本步 logits 更新 Δ (供下一步) --------------------
    @torch.no_grad()
    def update_deltas_from_logits(self, logits: torch.Tensor):
        if not self.config.enabled:
            return

        layout = BATCH_CTX.get()
        if layout is None or logits is None:
            return

        req_ids = layout.req_ids
        n_map = min(logits.shape[0], len(req_ids), len(layout.num_scheduled))

        valid_rows = [
            r for r in range(n_map)
            if layout.num_scheduled[r] == 1
        ]

        if not valid_rows:
            self.deltas = {}
            return

        logits_valid = logits[valid_rows]

        k = min(self.config.top_k, logits_valid.shape[-1])
        top_vals, top_idx = torch.topk(logits_valid, k, dim=-1)

        p = torch.softmax(top_vals.float(), dim=-1)

        E = self.embed_weight
        emb = E[top_idx]

        e_soft = (p.unsqueeze(-1) * emb.float()).sum(dim=1)
        e_hard = emb[:, 0, :].float()

        delta = (e_soft - e_hard).to(E.dtype)

        # random_noise mode: replace Δ with equal-norm random vector
        if self.config.inject_mode == "random_noise":
            norms = delta.float().norm(dim=-1, keepdim=True).clamp(min=1e-9)
            noise = torch.randn_like(delta.float())
            noise = noise / noise.norm(dim=-1, keepdim=True).clamp(min=1e-9) * norms
            delta = noise.to(E.dtype)

        self.deltas = {
            req_ids[r]: delta[i].detach()
            for i, r in enumerate(valid_rows)
        }

#         print(
#     "[delta]",
#     "valid_rows=", valid_rows,
#     "req_ids=", [req_ids[r] for r in valid_rows],
#     "delta_norm=", delta.float().norm(dim=-1).tolist(),
#     "stored=", list(self.deltas.keys()),
# )
