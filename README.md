Language:  **CH** / [EN](README.en.md)

# Residual Thinking Injection (RTI)

*Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement* · **AAAI 2027**

[安装与评测](#安装与评测) · [复现结果与运行日志](results_log/seed46/README.md)

## 方法

自回归解码在每一步只输出一个 token。RTI 利用模型对其他候选 token 的评分，为下一步解码构造残差更新。整个过程发生在推理阶段，模型权重保持固定。

![论文图 1 · RTI 解码流程与注入位置](assets/fig_concept.png)

1. **构造软嵌入。** 对前 *K* 个候选 token 的 logits 做归一化，再按概率对其嵌入加权求和。
2. **减去实际输出 token 的嵌入。** 以第 *t* 步实际输出的 token 为锚点，计算差分 Δ = *e*<sub>soft</sub> − *e*<sub>hard</sub>。
3. **在下一步注入。** 在第 *t* + 1 步，将 αΔ 加到第一个 Transformer block 的注意力层之后、MLP 之前的残差流。

### 伪代码

对应论文算法 1。E 为 token 嵌入表，α 为注入强度，P 为启用注入的解码步集合。

![论文算法 1 · RTI 解码与注入流程](assets/algorithm-1.png)

## 差分 Δ 的数学推导

令 $a$ 为实际输出的 token，$E[v]$ 为 token $v$ 的嵌入，$q(v)$ 为在 top-$K$ 内重新归一化后的概率（候选集外为零）。记 $\epsilon=1-q(a)$。

### 从熵到差分范数

给定当前步的 logits $z$ 和前 $K$ 个候选组成的集合 $C$，先在 $C$ 内重新归一化。探针计算的是这个分布的 Shannon 熵：

$$
q(v)=\frac{\exp z_v}{\sum_{u\in C}\exp z_u}\quad(v\in C),
\qquad H(q)=-\sum_{v\in C}q(v)\log q(v).
$$

熵描述候选概率有多分散。要把它与 RTI 的更新联系起来，可以先把概率拆成锚点质量 $q(a)=1-\epsilon$ 和备选质量 $\epsilon$。当 $\epsilon>0$ 时，令 $r(v)=q(v)/\epsilon$（$v\ne a$），则备选分布 $r$ 的概率和为 1。代入熵定义，并使用 $\log(\epsilon r(v))=\log\epsilon+\log r(v)$，得到

$$
H(q)=-(1-\epsilon)\log(1-\epsilon)-\epsilon\log\epsilon+\epsilon H(r).
$$

前两项度量锚点与整个备选集合之间的概率分配，最后一项记录备选集合内部的分散程度。固定 $r$ 时，

$$
\frac{\mathrm d H}{\mathrm d\epsilon}
=\log\frac{1-\epsilon}{\epsilon}+H(r).
$$

如果锚点是概率最大的 token，则 $\epsilon\max_v r(v)\le 1-\epsilon$。再由 $H(r)\ge-\log\max_v r(v)$，可知上式非负。也就是说，在备选分布的形状固定、锚点始终为众数的情况下，增加备选质量会使熵非减。

下一步是把备选质量与嵌入联系起来。P1 给出 $\|\Delta\|\le\epsilon D_{\max}$，P3 则给出精确分解 $\|\Delta\|=\epsilon\|c-E[a]\|$。其中 $c$ 是备选嵌入的加权质心。即使 $\epsilon$ 较大，方向相反的偏移也可能抵消，使质心靠近锚点。论文图 2 测量的是实际模型中熵与范数的相关性。该探针取 argmax 作为锚点，实际解码用输出的 token。

### P1 · 范数上界

**动机。** RTI 每一步都能从 logits 构造更新。我们希望回答的是，模型已把大部分概率给实际输出的 token 时，更新会不会自然变小。范数上界用锚点之外的总概率质量来回答这个问题，也适用于采样输出和 argmax 不一致的情况。

锚点项 $q(a)(E[a]-E[a])$ 为零。对剩余项应用三角不等式，得到

$$
\Delta=\sum_{v\ne a}q(v)(E[v]-E[a]),\qquad
\|\Delta\|\le\sum_{v\ne a}q(v)\|E[v]-E[a]\|\le\epsilon D_{\max},
$$

其中 $D_{\max}=\max_{u,v}\|E[u]-E[v]\|$。因此，当概率质量集中到实际输出的 token 时，差分趋于零。若锚点按分布 $\pi$ 采样，对右侧上界按 $\pi$ 取期望，得到

$$
\mathbb E_{a\sim\pi}\|\Delta\|\le D_{\max}\left(1-\sum_v\pi(v)q(v)\right).
$$

当 $\pi=q$ 时，括号内为 Gini 不纯度。实际范数还取决于各偏移向量是否抵消，因此范数与熵的关系由探针实验测量。

### P2 · 注入方向的一阶效应

**动机。** P1 解释更新能有多大，但等长的两个向量可能把下游读出推向相反方向。这里用一阶展开把长度和方向的作用分开，也说明为什么实验要拿等范数随机方向作对照。

设 $g$ 是在残差状态 $h$ 处可微的标量读出。对扰动 $\delta$ 做一阶展开，

$$
g(h+\delta)-g(h)=\nabla g(h)^\top\delta+o(\|\delta\|).
$$

固定范数时，一阶效应由扰动在读出梯度上的投影决定。若 $\mathbb E[\delta\mid h]=0$，则条件期望满足 $\mathbb E[\nabla g(h)^\top\delta\mid h]=0$。对 RTI，投影为 $\alpha\nabla g(h)^\top\Delta$，其符号取决于当前状态和读出。

### P3 · 备选嵌入的加权质心

**动机。** 直接使用软嵌入会带上已输出 token 的绝对嵌入。RTI 做减法，是为了提取相对于当前 token 的位移。质心分解给出这段位移的终点，并说明备选概率质量和嵌入几何各自起什么作用。

当 $\epsilon>0$，令 $c=\epsilon^{-1}\sum_{v\ne a}q(v)E[v]$。将平方距离围绕 $c$ 展开，交叉项因 $\sum_{v\ne a}q(v)(c-E[v])=0$ 而消失：

$$
\sum_{v\ne a}q(v)\|u-E[v]\|^2
=\epsilon\|u-c\|^2+\sum_{v\ne a}q(v)\|c-E[v]\|^2.
$$

所以 $c$ 是该目标的唯一最小点。将软嵌入写成 $(1-\epsilon)E[a]+\epsilon c$，即可得到 $\Delta=\epsilon(c-E[a])$。差分沿锚点指向备选质心的方向，大小由备选概率质量与质心距离共同决定。


## 机制分析与消融

![论文图 2 · 差分范数分析](assets/fig_mechanism.png)

在四种模型配置的探针分析中，差分范数与 top-*K* 熵的 Pearson 相关系数为 0.93–0.96。图 2 展示 Qwen3-4B 思考模式的结果。这里的探针使用 logit 最高的 token 作为锚点，RTI 解码则使用实际输出的 token。

![论文图 3 · HumanEval 方向消融](assets/fig_ablation.png)

在 HumanEval 的单 seed 实验中，等范数的随机方向在 Qwen3-4B 和 Qwen3-8B 上都接近基线，原始差分则在两个模型上均提高了准确率。

## 主实验结果

对应论文表 2，分数均为百分比。MATH500、MBPP 和 HumanEval 取 seeds 46–48 的平均值，AIME 2025 报告 seed 46 的 pass@8。加粗表示同一模型下的最佳成绩。

![论文表 2 · Qwen3 主实验结果](assets/main-results.png)

## 安装与评测

在已安装 vLLM 的 Linux GPU 环境中，从仓库根目录运行。请自行准备模型和 JSONL 数据。以下命令演示评测入口，运行基线时加上 `--baseline` 并更换输出路径。

```bash
python -m pip install -e '.[test]'
python -m pytest tests
PYTHONPATH=. python examples/run_batch.py --model ./models/Qwen3-4B \
  --data "$PWD/data/math500/test.jsonl" --dataset-name math500 \
  --output-file ./output/ours/batch_output.jsonl --prompt-format chat \
  --seed 46 --alpha 0.8 --residual-top-k 8 --max-tokens 8192
```

## 复现结果与运行日志

因作者的工作变动，我无法继续访问原实验服务器，因此在新环境中重新开展代码效果复现实验，复现论文的主要结果。[复现结果与运行日志](results_log/seed46/README.md)涵盖 MATH500、HumanEval、MBPP 和 IFEval 四个任务，共约 20 组模型与任务组合。每组均使用引擎 seed 46，分别运行基线和 RTI。
