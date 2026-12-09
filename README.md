[EN](README.en.md) / **CH**

# Residual Thinking Injection (RTI)

*Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement* · **AAAI 2027**

> **预计开源日期 · 2027 年 1 月 10 日。** 代码正在进行发布前检查。安装和实验复现说明将随代码一同发布。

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

### P1 · 范数上界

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

设 $g$ 是在残差状态 $h$ 处可微的标量读出。对扰动 $\delta$ 做一阶展开，

$$
g(h+\delta)-g(h)=\nabla g(h)^\top\delta+o(\|\delta\|).
$$

固定范数时，一阶效应由扰动在读出梯度上的投影决定。若 $\mathbb E[\delta\mid h]=0$，则条件期望满足 $\mathbb E[\nabla g(h)^\top\delta\mid h]=0$。对 RTI，投影为 $\alpha\nabla g(h)^\top\Delta$，其符号取决于当前状态和读出。

### P3 · 备选嵌入的加权质心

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
