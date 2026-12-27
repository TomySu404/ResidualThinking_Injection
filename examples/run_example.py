# examples/run_example.py
# -----------------------------------------------------------------------------
# 两种使用方式, 任选其一。
#
# 【方式 A: 单进程, 不必安装本包】(适合快速试验)
#   直接保证能 import 到 residual_injection 包 (例如把 src 加进 PYTHONPATH,
#   或先 `pip install -e .`), 然后在构造 LLM 前调用 enable_residual_injection。
#
# 【方式 B: 插件模式, 推荐】(支持 V1 多进程)
#   先 `pip install -e .`, 设置环境变量后, *不需要* 调用 enable_residual_injection,
#   vLLM 会自动通过 entry-point 加载本插件:
#       export RESIDUAL_INJECTION_ALPHA=1.0
#       export RESIDUAL_INJECTION_TOP_K=8
#   然后照常构造 LLM (仍需 hf_overrides 把架构指向 LlamaForResidualInjection)。
#
# 无论哪种方式, 这几个约束都必须满足:
#   enforce_eager=True / enable_chunked_prefill=False / TP=1 / Llama 系模型
#
# 命令行参数见 --help; 也可用 examples/scripts/run_example.sh 在脚本顶部配置后启动。
# -----------------------------------------------------------------------------

from __future__ import annotations

import argparse
import os


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Residual injection vLLM 示例")
    p.add_argument("--model", default="meta-llama/Llama-3.2-1B-Instruct", help="HuggingFace 模型名或路径")
    p.add_argument("--alpha", type=float, default=1.0, help="注入强度系数 α")
    p.add_argument("--top-k", type=int, default=8, dest="top_k", help="Top-K 软嵌入")
    p.add_argument(
        "--plugin-mode",
        action="store_true",
        help="使用 vLLM 插件模式 (需 pip install -e .); 否则为单进程 enable_residual_injection",
    )
    p.add_argument("--gpu-memory-utilization", type=float, default=0.6, dest="gpu_memory_utilization")
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9, dest="top_p")
    p.add_argument("--max-tokens", type=int, default=128, dest="max_tokens")
    p.add_argument(
        "--prompt",
        action="append",
        dest="prompts",
        help="生成用的 prompt, 可多次指定; 未指定则用内置示例",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.plugin_mode:
        os.environ["RESIDUAL_INJECTION_ALPHA"] = str(args.alpha)
        os.environ["RESIDUAL_INJECTION_TOP_K"] = str(args.top_k)
        os.environ["RESIDUAL_INJECTION_ENABLED"] = "1"
    else:
        from residual_injection import enable_residual_injection

        enable_residual_injection(alpha=args.alpha, top_k=args.top_k)

    from residual_injection import hf_overrides_for_model
    from vllm import LLM, SamplingParams

    hf_overrides = hf_overrides_for_model(args.model)
    print(f"Residual architecture: {hf_overrides['architectures'][0]}")

    prompts = args.prompts or [
        "用一句话解释什么是残差连接。",
        "Write a haiku about autumn rain.",
    ]

    llm = LLM(
        model=args.model,
        enforce_eager=True,
        enable_chunked_prefill=False,
        tensor_parallel_size=1,
        gpu_memory_utilization=args.gpu_memory_utilization,
        hf_overrides=hf_overrides,
    )

    sampling = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
    )

    for o in llm.generate(prompts, sampling):
        print("=" * 60)
        print("PROMPT:", o.prompt)
        print("OUTPUT:", o.outputs[0].text)


if __name__ == "__main__":
    main()
