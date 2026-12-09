**EN** / [CH](README.md)

# Residual Thinking Injection (RTI)

*Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement* · **AAAI 2027**

> **Planned open-source release · January 10, 2027.** The code is undergoing pre-release review. Installation and reproduction instructions will accompany the release.

## Method

Autoregressive decoding emits a single token at each step. RTI uses the model’s scores for the other candidates to construct a residual update for the next step. It runs at inference time with the model’s weights fixed.

![Paper Figure 1 · RTI decoding and injection site](assets/fig_concept.png)

1. **Build the soft embedding.** Normalize the logits over the top *K* candidates and take the probability-weighted average of their embeddings.
2. **Subtract the emitted token’s embedding.** The difference Δ = *e*<sub>soft</sub> − *e*<sub>hard</sub> is anchored to the token actually emitted at step *t*.
3. **Inject on the next step.** At step *t* + 1, add αΔ to the residual stream after attention in the first Transformer block, before the MLP.

### Pseudocode

Based on Algorithm 1 in the paper. E is the token embedding table, α is the injection strength, and P is the set of steps where injection is enabled.

![Paper Algorithm 1 · RTI decoding and injection](assets/algorithm-1.png)

## Mathematical derivation of Δ

Let $a$ be the emitted token, $E[v]$ the embedding of token $v$, and $q(v)$ its probability renormalized over the top-$K$ candidates and extended by zero elsewhere. Write $\epsilon=1-q(a)$.

### P1 · Norm bound

The anchor term $q(a)(E[a]-E[a])$ vanishes. Applying the triangle inequality to the remaining terms gives

$$
\Delta=\sum_{v\ne a}q(v)(E[v]-E[a]),\qquad
\|\Delta\|\le\sum_{v\ne a}q(v)\|E[v]-E[a]\|\le\epsilon D_{\max},
$$

where $D_{\max}=\max_{u,v}\|E[u]-E[v]\|$. The differential therefore vanishes as probability mass concentrates on the emitted token. If the anchor is sampled from $\pi$, averaging the upper bound over $\pi$ yields

$$
\mathbb E_{a\sim\pi}\|\Delta\|\le D_{\max}\left(1-\sum_v\pi(v)q(v)\right).
$$

When $\pi=q$, the expression in parentheses is Gini impurity. The actual norm also depends on cancellation among the embedding offsets. The probes measure its relationship with entropy.

### P2 · First-order effect of direction

For a scalar readout $g$ differentiable at residual state $h$, a perturbation $\delta$ gives

$$
g(h+\delta)-g(h)=\nabla g(h)^\top\delta+o(\|\delta\|).
$$

At a fixed norm, the first-order effect is determined by the projection onto the readout gradient. If $\mathbb E[\delta\mid h]=0$, then $\mathbb E[\nabla g(h)^\top\delta\mid h]=0$. For RTI, the projection is $\alpha\nabla g(h)^\top\Delta$, whose sign depends on the state and readout.

### P3 · Weighted centroid of the alternatives

For $\epsilon>0$, let $c=\epsilon^{-1}\sum_{v\ne a}q(v)E[v]$. Expanding the squared distances around $c$ cancels the cross term because $\sum_{v\ne a}q(v)(c-E[v])=0$:

$$
\sum_{v\ne a}q(v)\|u-E[v]\|^2
=\epsilon\|u-c\|^2+\sum_{v\ne a}q(v)\|c-E[v]\|^2.
$$

Hence $c$ uniquely minimizes the objective. Writing the soft embedding as $(1-\epsilon)E[a]+\epsilon c$ gives $\Delta=\epsilon(c-E[a])$. The differential points from the anchor toward the alternative centroid, with magnitude determined by both the alternative mass and the distance to that centroid.


## Mechanism and ablation

![Paper Figure 2 · Differential norm diagnostics](assets/fig_mechanism.png)

**Differential magnitude.** In the diagnostic probes, the differential norm correlates with top-*K* entropy across four model conditions (Pearson *r* = 0.93–0.96). Figure 2 shows the Qwen3-4B thinking-mode probe. These diagnostics use the highest-logit token as the anchor. RTI decoding uses the emitted token.

![Paper Figure 3 · Direction ablation on HumanEval](assets/fig_ablation.png)

**Direction at matched norm.** On single-seed HumanEval runs, replacing the differential with an equal-norm random direction produced scores close to baseline for both Qwen3-4B and Qwen3-8B. The original differential improved accuracy in both cases.

## Main results

Paper Table 2. Scores are percentages. MATH500, MBPP, and HumanEval are averaged over seeds 46–48. AIME 2025 reports pass@8 at seed 46. Bold marks the best scores within each model.

![Paper Table 2 · Qwen3 main results](assets/main-results.png)
