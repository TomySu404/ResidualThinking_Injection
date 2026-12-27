**EN** / [CH](README.md)

# Residual Thinking Injection (RTI)

*Residual Thinking Injection: Rethinking Soft Token Signals for LLM Reasoning Enhancement* · **AAAI 2027**

[Installation and evaluation](#running-rti) · [Reproduction results and logs](results_log/seed46/README.en.md) · [Examples and batch presets](examples/README.md)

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

### From entropy to the differential norm

Given logits $z$ and the set $C$ of the top $K$ candidates, renormalize within $C$. The probes use the Shannon entropy of this distribution:

$$
q(v)=\frac{\exp z_v}{\sum_{u\in C}\exp z_u}\quad(v\in C),
\qquad H(q)=-\sum_{v\in C}q(v)\log q(v).
$$

Entropy measures how spread out the candidate probabilities are. To connect it to the RTI update, split the probability mass into anchor mass $q(a)=1-\epsilon$ and alternative mass $\epsilon$. When $\epsilon>0$, define $r(v)=q(v)/\epsilon$ for $v\ne a$. The alternative probabilities sum to one. Substituting into the entropy definition and using $\log(\epsilon r(v))=\log\epsilon+\log r(v)$ gives

$$
H(q)=-(1-\epsilon)\log(1-\epsilon)-\epsilon\log\epsilon+\epsilon H(r).
$$

The first two terms describe the split between the anchor and the alternatives as a group. The last term accounts for how probability is distributed within the alternatives. Holding $r$ fixed gives

$$
\frac{\mathrm d H}{\mathrm d\epsilon}
=\log\frac{1-\epsilon}{\epsilon}+H(r).
$$

If the anchor remains the most probable token, $\epsilon\max_v r(v)\le 1-\epsilon$. Since $H(r)\ge-\log\max_v r(v)$, the derivative is nonnegative. Thus entropy is nondecreasing with alternative mass along a fixed alternative distribution while the anchor remains modal.

The next step connects that mass to the embedding space. P1 bounds the norm by $\epsilon D_{\max}$, and P3 gives the exact decomposition $\|\Delta\|=\epsilon\|c-E[a]\|$, where $c$ is the weighted centroid of the alternatives. Opposing offsets can cancel and place the centroid close to the anchor even when $\epsilon$ is substantial. Figure 2 measures the entropy–norm association in the model. The probe uses the argmax anchor, while RTI decoding uses the emitted token.

### P1 · Norm bound

**Motivation.** RTI can construct an update at every decoding step. We ask whether it becomes small when the model assigns most of its probability to the emitted token. The norm bound answers this in terms of the total mass outside the anchor, including when sampling emits a token other than the argmax.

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

**Motivation.** P1 bounds the size of the update. Two vectors of that size can still move a downstream readout in opposite directions. A first-order expansion separates magnitude from alignment with the readout gradient and motivates the matched-norm random-direction control.

For a scalar readout $g$ differentiable at residual state $h$, a perturbation $\delta$ gives

$$
g(h+\delta)-g(h)=\nabla g(h)^\top\delta+o(\|\delta\|).
$$

At a fixed norm, the first-order effect is determined by the projection onto the readout gradient. If $\mathbb E[\delta\mid h]=0$, then $\mathbb E[\nabla g(h)^\top\delta\mid h]=0$. For RTI, the projection is $\alpha\nabla g(h)^\top\Delta$, whose sign depends on the state and readout.

### P3 · Weighted centroid of the alternatives

**Motivation.** The soft embedding includes the absolute embedding of the emitted token. RTI subtracts that anchor to extract a displacement relative to the token already chosen. The centroid decomposition identifies where that displacement points and separates the effects of alternative probability mass and embedding geometry.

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

## Running RTI

Use a Linux GPU environment with vLLM installed. Run from the repository root with your own model and JSONL data. The example illustrates the CLI. Add `--baseline` and change the output path for a baseline run.

```bash
python -m pip install -e '.[test]'
python -m pytest tests
PYTHONPATH=. python examples/run_batch.py --model ./models/Qwen3-4B \
  --data "$PWD/data/math500/test.jsonl" --dataset-name math500 \
  --output-file ./output/ours/batch_output.jsonl --prompt-format chat \
  --seed 46 --alpha 0.8 --residual-top-k 8 --max-tokens 8192
```

## Reproduction results and logs

After a job change, we lost access to the original server and reran experiments in a new environment to reproduce the main findings. [Results and logs](results_log/seed46/README.en.md) cover 23 model–benchmark pairs across MATH500, HumanEval, MBPP, and IFEval. Each pair compares the baseline with RTI using engine seed 46.
