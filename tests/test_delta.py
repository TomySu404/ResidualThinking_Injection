# tests/test_delta.py
# Δ 计算逻辑自检 (CPU 可跑, 与 vLLM 无关)。
#   pytest tests/  或直接 python tests/test_delta.py
import torch


def compute_delta(logits: torch.Tensor, E: torch.Tensor, top_k: int) -> torch.Tensor:
    """logits:[B,V], E:[V,D] -> Δ:[B,D] = e_soft - e_top1 (与运行时实现一致)。"""
    k = min(top_k, logits.shape[-1])
    top_vals, top_idx = torch.topk(logits, k, dim=-1)
    p = torch.softmax(top_vals.float(), dim=-1)
    emb = E[top_idx]
    e_soft = (p.unsqueeze(-1) * emb.float()).sum(dim=1)
    e_hard = emb[:, 0, :].float()
    return e_soft - e_hard


def _naive_single(logits_row, E, top_k):
    k = min(top_k, logits_row.numel())
    vals, idx = torch.topk(logits_row, k)
    p = torch.softmax(vals.float(), dim=0)
    e_soft = torch.zeros(E.shape[1])
    for j in range(k):
        e_soft += p[j].item() * E[idx[j]].float()
    return e_soft - E[idx[0]].float()


def test_vectorized_matches_naive():
    torch.manual_seed(0)
    V, D, B, K = 100, 16, 4, 5
    logits, E = torch.randn(B, V), torch.randn(V, D)
    delta = compute_delta(logits, E, K)
    assert tuple(delta.shape) == (B, D)
    for b in range(B):
        ref = _naive_single(logits[b], E, K)
        assert (delta[b] - ref).abs().max().item() < 1e-4


def test_onehot_gives_zero_delta():
    V, D = 100, 16
    E = torch.randn(V, D)
    sharp = torch.full((1, V), -50.0)
    sharp[0, 7] = 50.0
    assert compute_delta(sharp, E, 5).norm().item() < 1e-3


if __name__ == "__main__":
    test_vectorized_matches_naive()
    test_onehot_gives_zero_delta()
    print("OK: 全部通过。")
