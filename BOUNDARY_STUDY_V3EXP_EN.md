# BOUNDARY STUDY ON VERIFIED ITERATIVE QLoRA SELF-TRAINING: STRUCTURAL DIVERSITY CONSERVATION VERSUS CAPABILITY COLLAPSE

**NonNULL Framework — Experimental Research Branch (`v3.0-exp`): Preregistered Empirical Boundary & Negative-Result Study**

* **Author:** Giang Nhan Nghia (*The NonNULL Project*)
* **Study Archive ID:** `NonNULL-Boundary-Study-v3exp` *(Experimental research branch of **NonNULL Framework**, executed on the framework's verification infrastructure; completed when `v2.0` was the latest release — current official production release is [`v2.1.0`](https://doi.org/10.5281/zenodo.24491428))*
* **Completion Date:** December 24, 2026
* **Hardware Testbed:** 1x NVIDIA L4 (22.03 GiB usable VRAM on Google Colab Pro), 4-bit quantized frozen backbone, $100\%$ deterministic external verification
* **Ecosystem Repository:** [GitHub: GiangNhanNghia/NonNULL-Framework](https://github.com/GiangNhanNghia/NonNULL-Framework)

---

## Abstract

Recent literature on **Model Collapse** warns that recursively training generative models on their own synthetic outputs progressively truncates long-tail distributions, degrading both output diversity and multi-sample reasoning coverage ($\text{Pass@}k$). In this technical note, we design and evaluate **Mirror Conservation**—an iterative *Reset-from-Base QLoRA* ($r = 16$) self-training protocol combining canonical structural cluster deduplication of valid solutions, length-normalized rarity weighting, `fp32` Top-$64$ cached Forward KL regularization, and post-hoc weight-space interpolation (**WiSE-FT**, $\alpha = 0.5$)—directly against standard **Verified Top-1 SFT (STaR / Rejection Sampling)** and **Naive Self-Training** on `Qwen2.5-7B-Instruct` across Mathematical Reasoning (`GSM8K` + `MATH`, $t = 0 \dots 3$) and Python Code Synthesis (`MBPP` $\to$ `HumanEval`, $t = 0 \dots 5$).

Under a **Preregistered Fair Comparison Protocol** employing sample-size-unbiased **Exact Hurlbert Rarefaction** ($\text{budget} = 50{,}000$ 3-grams) and interleaved **Delete-1-Group Jackknife** variance estimation ($K = 20$), our experiments uncover a sharp **two-sided boundary condition**:

1. **Significant Diversity Conservation Over `Verified Top-1`:** `Mirror + WiSE 0.5` prevents the severe lexical-structural diversity erosion suffered by `Top-1 + WiSE 0.5` across every evaluated benchmark, exceeding the preregistered $\Delta = 0.015$ threshold with high statistical significance ($+0.0191$ on Math $t=3$, $+0.0406$ on Python $t=3$, and $+0.0398$ on Python $t=5$; all $p < 10^{-6}$). This confirms that post-hoc weight interpolation (`WiSE-FT 0.5`) alone cannot recover the generational diversity pruned by Top-1 selection.
2. **Negative Result / Boundary Limit on Problem-Solving Capability ($\text{Pass@}32$):** Contrary to our initial hypothesis, under low-rank `QLoRA` ($r = 16$, $\sim 0.52\%$ trainable parameters) reset from a frozen base backbone with $100\%$ deterministic verifiers, **`Verified Top-1` exhibits zero $\text{Pass@}32$ collapse** even after $5$ recursive generations on HumanEval ($93.29\%$ at $t=5$ despite a $-25.7\%$ drop in raw `valid_d3`). Furthermore, when `WiSE-FT 0.5` is applied symmetrically across all arms, the independent diversity margin of `Mirror + WiSE 0.5` over unfiltered `Naive + WiSE 0.5` narrows below the practical effect threshold ($+0.0065$ on Math and $+0.0030$ on Python), while all three arms tie statistically on both $\text{Pass@}32$ and $\text{Pass@}1$ (total discordant McNemar pairs $b + c \le 8$, all $p \ge 0.289$).

Yielding an overall preregistered verdict of **`SMALL_OR_UNCLEAR`**, we publish this study in full as a **transparent boundary and negative-result report**: delineating the exact regime in which frozen backbones plus low-rank adapters naturally resist capability collapse, and establishing mandatory pre-check rules for single-GPU self-training research.

---

## 1. Problem Statement & Tested Hypotheses

When Large Language Models (LLMs) self-improve across multiple generations of sampling and external filtering (*Iterative Rejection Sampling / STaR*), standard practice retains only the single highest-probability valid solution ($y^+$) per training prompt. From a distributional perspective, this greedy selection induces progressive variance contraction across generations $t$: probability mass concentrates onto a single dominant template while valid low-probability reasoning trajectories in the distribution tail ($\mathcal{Y}^-_{\text{valid}}$) are systematically pruned.

We formulated two falsifiable empirical hypotheses under strict single-GPU constraints (**1x 24 GB VRAM GPU**, frozen 4-bit backbone):

* **Hypothesis H1 (Multi-Sample Capability Collapse Under Top-1):** Across recursive self-training generations ($t = 1 \dots 5$), `Verified Top-1` will substantially degrade both structural output diversity and large-budget problem solvability ($\text{Pass@}32$), even if greedy accuracy ($\text{Pass@}1$) remains stable.
* **Hypothesis H2 (Independent Advantage of Mirror Conservation):** Explicitly harvesting structurally distinct valid tail clusters paired with mode-covering Forward KL regularization ($\mathcal{L}_{\text{Mirror}}$) will retain $\ge +3.0\text{ pp}$ higher $\text{Pass@}32$ and substantially higher diversity ($\Delta \text{fixed_d3} \ge 0.015$) than both `Verified Top-1` and `Naive Self-Training`, even when all baselines are granted equal access to post-hoc `WiSE-FT` weight interpolation.

> \*\*Scientific Integrity Commitment:\*\* If simpler baselines (`Top-1 + WiSE-FT` or `Naive + WiSE-FT`) match task capability and Hypothesis H1 fails to materialize, the proposed method must not be promoted to a major framework upgrade and is instead archived verbatim as an empirical boundary study.

---

## 2. Methodology & Execution Architecture

### 2.1. Iterative Reset-from-Base QLoRA Self-Training

To prevent quantization gradient drift from compounding across generations, synthetic training candidates at generation $t \ge 1$ are sampled from the previous generation's policy $\pi_{\theta^{(t-1)}}$ (with $\pi_{\theta^{(0)}} \equiv \pi_{\text{base}}$), whereas the new LoRA adapter $\theta^{(t)}$ is always initialized fresh atop the frozen 4-bit NF4 backbone $\pi_{\text{base}}$ (`r = 16`, `lora_alpha = 32`, targeting all 7 linear projections `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).

During Step 1 of generation $t$, $\pi_{\theta^{(t-1)}}$ samples $K_{\text{train}} = 16$ candidates per training prompt ($T = 0.8$, $\text{top_p} = 0.95$) and persists per-token log-probabilities (`token_logprobs`) directly to disk, enabling zero-VRAM length-normalized log-probability scoring in Step 2:

```math
\bar{\ell}(y \mid x) = \frac{1}{|y|} \sum_{s=1}^{|y|} \log \pi_{\theta^{(t-1)}}(y_s \mid x, y_{\lt s})
```

### 2.2. Canonical Structural Deduplication & Tail Weighting ($\mathcal{L}_{\text{Mirror}}$)

Given the subset of candidates passing the deterministic verifier, $\mathcal{Y}_{\text{valid}}(x) = {y \in \mathcal{Y}(x) \mid V(x, y) = 1}$:

1. **Head Selection ($y^+$):** $y^+ = \arg\max_{y \in \mathcal{Y}_{\text{valid}}(x)} \bar{\ell}(y \mid x)$.
2. **Mandatory Pre-Weight Structural Cluster Deduplication:**

   * **Python Code:** Parse into an Abstract Syntax Tree (`AST`), strip docstrings/comments, and alpha-rename all function identifiers, arguments, and local variables to canonical placeholders (`FUNC`, `VAR_0`, `VAR_1`, ...) so superficial variable-renaming clones collapse into identical structural signatures.
   * **Mathematics:** Extract normalized intermediate equation chains (or canonical commutative expression trees on Countdown arithmetic).
   * **Drop Head Clones:** Discard the entire structural cluster matching $y^+$, and across remaining distinct clusters satisfying structural distance $d_{\text{struct}} \ge 1 - \tau_{\text{dup}}$, retain **at most $1$ cleanest representative** (highest $\bar{\ell}$) per cluster (up to $M_{\text{tail}} = 4$ tail clusters) to form $\mathcal{Y}^-_{\text{valid}}(x)$.
3. **Per-Prompt Normalized Rarity & Structural Diversity Weights:**

```math
\tilde{w}(y^-) = \mathrm{clip}\left(\exp\left(\gamma_{\mathrm{rare}} \cdot \left[\bar{\ell}(y^+ \mid x) - \bar{\ell}(y^- \mid x)\right]\right), 1.0, w_{\max}\right) \cdot \left(1 + \eta_{\mathrm{struct}} \cdot d_{\mathrm{struct}}(y^-, y^+)\right)
```

```math
w(y^-) = \frac{\tilde{w}(y^-)}{\sum_{y' \in \mathcal{Y}^-_{\mathrm{valid}}(x)} \tilde{w}(y')}, \qquad \sum_{y^- \in \mathcal{Y}^-_{\mathrm{valid}}(x)} w(y^-) = 1
```

Enforcing $\sum w(y^-) = 1$ per prompt prevents easy prompts (which yield many valid completions) from dominating gradient updates over hard prompts, while allowing continuous monitoring of Effective Sample Size $\text{ESS}(x) = \left(\sum_{y^-} w(y^-)^2\right)^{-1}$.

### 2.3. `fp32` Top-$k$ Cached Forward KL with Remainder Bin $p_{\text{rest}}$

To preserve the mode-covering property of forward KL divergence $D_{\text{KL}}(\pi_{\text{base}} \| \pi_\theta)$ across Qwen2.5's $152\text{k}$-token vocabulary without holding a separate reference copy in VRAM during training, a dedicated forward-only subprocess precomputes the Top-$k$ reference probabilities ($k = 64$, stored as `int32` indices + `fp16` probabilities) alongside an exact remainder probability bin $p_{\text{rest}, s} = \max!\left(\varepsilon,, 1 - \sum_{i=1}^k p_{\text{base}, s, i}\right)$ at every response token position $s$.

During QLoRA optimization, student logits are cast strictly to `float32` prior to `softmax` to eliminate `fp16`/`bf16` underflow or `NaN` instabilities in $q_{\text{rest}, s} = \max!\left(\varepsilon,, 1 - \sum_{i=1}^k q_{\theta, s, i}\right)$ with $\varepsilon = 10^{-6}$:

```math
D_{\mathrm{KL}}^{\mathrm{top}-k}\left(\pi_{\mathrm{base}} \| \pi_\theta\right) = \frac{1}{|y|} \sum_{s=1}^{|y|} \left[\sum_{i=1}^{k} p_{\mathrm{base}, s, i} \log\frac{p_{\mathrm{base}, s, i}}{q_{\theta, s, i}} + p_{\mathrm{rest}, s} \log\frac{p_{\mathrm{rest}, s}}{q_{\mathrm{rest}, s}}\right]
```

The composite `Mirror Conservation` objective on each solvable training prompt $x$ is:

```math
\mathcal{L}_{\mathrm{Mirror}}(x) = \mathcal{L}_{\mathrm{NLL}}(y^+) + \lambda_{\mathrm{neg}} \cdot \mathbf{1}\left[|\mathcal{Y}^-_{\mathrm{valid}}(x)| > 0\right] \sum_{y^- \in \mathcal{Y}^-_{\mathrm{valid}}(x)} w(y^-) \mathcal{L}_{\mathrm{NLL}}(y^-) + \beta_{\mathrm{KL}} D_{\mathrm{KL}}^{\mathrm{top}-k}\left(\pi_{\mathrm{base}} \| \pi_\theta\right) + \lambda_{\mathrm{reg}} \|\theta_{\mathrm{LoRA}}\|_2^2
```

### 2.4. Post-Hoc Weight-Space Interpolation via WiSE-FT ($\alpha = 0.5$)

On a frozen backbone equipped with LoRA ($\Delta W = \frac{\alpha_{\text{LoRA}}}{r} B A$), linear weight-space interpolation (WiSE-FT) with mixing coefficient $\alpha \in [0, 1]$:

```math
W(\alpha) = W_{\mathrm{base}} + \alpha \left(W_{\mathrm{new}} - W_{\mathrm{base}}\right) = W_{\mathrm{base}} + \alpha \Delta W
```

is implemented identically by scaling the learned output projection matrices $B \leftarrow \alpha B$ (**requiring $0$ seconds of additional training** and recovering the exact base model at Zero-Point $\alpha = 0$). A central methodological pillar of our final evaluation is **applying `WiSE-FT 0.5` symmetrically across `Mirror`, `Verified Top-1`, and `Naive`** to isolate the intrinsic value of $\mathcal{L}_{\text{Mirror}}$ from generic weight-averaging regularization.

---

## 3. Experimental Setup & Preregistered Statistical Protocol

### 3.1. 4-Subprocess VRAM Isolation & Locked Hyperparameters

To prevent CUDA context fragmentation between the `vLLM` sampling engine and `PyTorch/PEFT` QLoRA training on a single L4 GPU (`22.03 GiB`), each generation runs across **4 isolated OS subprocesses** (`generate` $\to$ pure-CPU `verify_and_select` $\to$ `cache_ref_topk` $\to$ `train_mirror` with automatic `.pt` cache deletion).

* **Empirical Backend Selection (Phase 0.5 Micro-Benchmark):** Profiling $50\text{ prompts} \times 32\text{ samples}$ on NVIDIA L4 demonstrated that `vLLM` with `Qwen/Qwen2.5-7B-Instruct-AWQ` consumes only **$5.62\text{ GiB}$ for model weights**, leaving **$10.83\text{ GiB}$ for KV cache** at **$1{,}783\text{ tok/s}$**—substantially outperforming `BF16` ($14.53\text{ GiB}$ weights, $1{,}148\text{ tok/s}$). All generation steps were locked to `vllm_awq`, while QLoRA training ran on `unsloth/Qwen2.5-7B-Instruct-bnb-4bit`.
* **Pre-Flight Verification:** All **$54/54$ automated unit tests** ($41$ core V2 tests + $13$ V3 tests, verifying $< 2\%$ relative error between Top-$64$ Forward KL and full-vocab KL alongside `python -I` + `RLIMIT_DATA` sandboxed execution with a hard `3.0s` timeout) passed $100\%$. An end-to-end *Countdown* arithmetic smoke test ($160$ train / $40$ test, $t = 0 \dots 1$) completed in **$37.32\text{ min}$ (`1.70 CU`)** with zero `OOM` or `NaN` events.
* **Locked Hyperparameters Across All Runs:**

  * Sampling: $K_{\text{train}} = 16$, $K_{\text{test}} = 32$, `temperature = 0.8`, `top_p = 0.95`, `max_new_tokens = 512`, `seed = 42` (with deterministic per-generation offsets; all experimental arms branch from the exact same shared `gen0` candidate pool sampled once from `Base`).
  * QLoRA Training: $r = 16$, $\alpha_{\text{LoRA}} = 32$, `epochs = 2`, `lr = 1e-4` (cosine schedule, $5\%$ warmup), `per_device_batch_size = 1`, `grad_accum = 32`, `max_seq_length = 1024`, $\lambda_{\text{reg}} = 10^{-3}$.
  * Mirror Parameters: $\lambda_{\text{neg}} = 0.5$, $\beta_{\text{KL}} = 0.1$ ($0.0$ for `top1` and `naive`), $k_{\text{KL}} = 64$, $\gamma_{\text{rare}} = 1.0$, $w_{\max} = 4.0$, $\eta_{\text{struct}} = 0.5$, structural duplicate threshold $\tau_{\text{dup}} = 0.75$ (Math) and $0.80$ (Python). *(The $10\%$ real-data anchor arm `mirror_anchor` remained inactive at `n_real_anchors_added = 0` per protocol because `top1` did not exhibit $\text{Pass@}32$ collapse).*

### 3.2. Evaluation Domains & Surface Overlap Audit

1. **Mathematical Reasoning (`Phase 1 — Math`, $t = 0 \dots 3$):**

   * Training split: **$500$ problems** ($250$ `GSM8K` train + $250$ `MATH` Level 2–4).
   * Held-out test split: **$200$ problems** ($100$ `GSM8K` test + $100$ `MATH-500`), verified via canonical symbolic/fractional equivalence (`MathBenchmarkVerifier`).
2. **Python Code Synthesis (`Phase 2 — Python`, $t = 0 \dots 5$):**

   * Training split: **$374$ `MBPP` problems** (augmented with the first unit-test `assert` line in the prompt to disambiguate target function signatures).
   * Held-out test split (*cross-distribution transfer* from natural-language problem descriptions to docstring function completion): **$164$ `HumanEval` problems**, verified via isolated subprocess test execution.
   * *Lexical Overlap Audit:* Between the $374$ `MBPP` training prompts and $164$ `HumanEval` test prompts, there are **$0$ exact duplicates** and **$0$ pairs with `Jaccard >= 0.55`** (`max_jaccard = 0.3617`).

### 3.3. Preregistered Statistical Protocol: Exact Hurlbert Rarefaction & Delete-1-Group Jackknife

Raw distinct $n$-gram ratios (`valid_d3` = unique 3-grams / total 3-grams across valid completions) suffer from severe sample-size bias: arms producing terser solutions or fewer valid completions shrink the denominator and artificially inflate `distinct-3`. To eliminate both length bias and Monte Carlo subsampling variance:

1. **Exact Hurlbert Rarefaction at Fixed Budget $m = 50{,}000$ (`fixed_d3`):** Let $N$ denote the total number of 3-gram tokens pooled across test completions and $N_g$ denote the occurrence count of the $g$-th unique 3-gram type. The exact expected fraction of unique 3-grams in a without-replacement subsample of fixed size $m = 50{,}000$ (evaluated deterministically via log-gamma $\ln\Gamma$, **$0$ Monte Carlo noise**) is:

```math
\mathrm{fixed\_d3}(m) = \frac{1}{m} \sum_{g=1}^{V_3} \left[ 1 - \frac{\binom{N - N_g}{m}}{\binom{N}{m}} \right], \qquad (m = 50{,}000)
```

2. **Interleaved Delete-1-Group Jackknife ($K = 20$):** Because corpus-level `fixed_d3` is a non-linear pooled functional, standard problem-level bootstrap with replacement distorts cross-problem $n$-gram collisions. Test problems are sorted deterministically by `problem_id` and partitioned via interleaved striding (`[g::20]`) into $K = 20$ difficulty-balanced groups. Letting $\Delta_{(-k)}$ denote the paired metric difference when omitting group $k$, the Jackknife standard error and $95\%$ Student-$t$ confidence interval ($df = 19$, $t_{0.975, 19} = 2.093024$) are given by:

```math
\mathrm{SE}_{\mathrm{JK}} = \sqrt{\frac{K - 1}{K} \sum_{k=1}^{K} \left(\Delta_{(-k)} - \bar{\Delta}_{(\cdot)}\right)^2}, \qquad \mathrm{CI}_{95\%} = \hat{\Delta} \pm 2.093024 \cdot \mathrm{SE}_{\mathrm{JK}}
```

3. **Preregistered Decision Rule:** Independent value (`MIRROR_HAS_INDEPENDENT_VALUE`) on primary endpoints (`math_t3`, `python_t3`) requires `Mirror + WiSE 0.5` to exceed **both** `Top-1 + WiSE 0.5` **and** `Naive + WiSE 0.5` by $\Delta \ge +0.015$ with lower $\text{CI}_{95\%} > 0$, without degrading $\text{Pass@}32$ or $\text{Pass@}1$.

---

## 4. Empirical Results

### 4.1. Evolutionary Trajectory on Mathematical Reasoning (`GSM8K` + `MATH-500`, $t = 0 \dots 3$)

Table 1 summarizes all metrics across $4$ generations on the $200$-problem Math benchmark ($K_{\text{test}} = 32$ samples/problem).

**Table 1:** Multi-generation Math results (`Qwen2.5-7B-Instruct`, $200$ held-out test problems = $100$ GSM8K + $100$ MATH-500).

|Arm / Generation|Pass@1|Pass@16|**Pass@32** (Solved)|GSM8K / MATH (Pass@32)|Mean Valid Clusters|`valid_d3` (raw)|**`fixed_d3` ($50\text{k}$)**|Train ESS|Held-out Tail PPL|
|-|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
|**`t=0 Base` ($\pi_0$)**|65.23%|81.84%|**84.50%** (169/200)|99% / 70%|3.730|0.1952|**0.6457**|3.669|—|
|`t=1 naive`|65.70%|82.72%|85.50%|—|3.550|0.1745|—|3.448|4.1044|
|`t=2 naive`|64.97%|83.50%|87.00%|—|3.630|0.1740|—|3.464|3.8797|
|`t=3 naive`|66.00%|82.15%|84.00% (168/200)|98% / 70%|3.545|0.1667|0.6255|3.396|3.8547|
|**`t=3 naive + WiSE 0.5`**|65.91%|82.45%|**84.00%** (168/200)|98% / 70%|3.555|0.1685|**0.6263**|3.430|—|
|`t=1 top1`|65.22%|83.19%|86.50%|—|3.580|0.1640|—|3.367|4.7061|
|`t=2 top1`|66.05%|81.90%|84.50%|—|3.280|0.1436|—|3.261|4.5871|
|`t=3 top1`|66.41%|84.00%|86.50% (173/200)|100% / 73%|3.260|0.1343|0.5947|3.026|4.4173|
|**`t=3 top1 + WiSE 0.5`**|65.98%|83.14%|**85.50%** (171/200)|100% / 71%|3.440|0.1538|**0.6138**|3.395|—|
|`t=1 mirror`|65.83%|83.45%|87.00%|—|3.555|0.1750|—|3.351|4.0222|
|`t=2 mirror`|65.50%|82.54%|84.50%|—|3.495|0.1630|—|3.391|3.7008|
|`t=3 mirror`|65.62%|83.02%|86.00% (172/200)|99% / 73%|3.520|0.1681|0.6251|3.382|**3.6751**|
|**`t=3 mirror + WiSE 0.5`**|65.77%|83.21%|**86.00%** (172/200)|99% / 73%|**3.580**|**0.1775**|**0.6329**|3.353|—|

**Mechanistic Observations on Math:**

* Distributionally, `top1` contracts exactly as predicted: by $t=3$, `top1` reduces `fixed_d3` from `0.6457` (`Base`) down to `0.5947`, drops mean valid solution clusters from `3.730` to `3.260`, and inflates `Held-out Tail Perplexity` relative to `mirror` (`4.4173` vs. `3.6751`).
* However, this distributional narrowing **does not trigger capability collapse**: `top1` $\text{Pass@}32$ at $t=3$ reaches `86.50%` ($173/200$), statistically indistinguishable from `Base` (`84.50%`, $169/200$) and `mirror` (`86.00%`, $172/200$).

### 4.2. Extended Evolutionary Trajectory on Python Code Synthesis (`MBPP` $\to$ `HumanEval`, $t = 0 \dots 5$)

To test whether $3$ generations were simply too short for $\text{Pass@}32$ degradation to manifest, we extended the Python experiment out to **$5$ recursive generations** for `top1` and `mirror`.

**Table 2:** Multi-generation Python results (`Qwen2.5-7B-Instruct`, trained on $374$ MBPP problems, evaluated on $164$ held-out HumanEval problems at $K_{\text{test}} = 32$).

|Arm / Generation|Test Pass@1|Test Pass@16|**Test Pass@32** (Solved)|Valid AST Clusters|`valid_d3` ($\Delta$ vs Base)|**`fixed_d3` ($50\text{k}$)**|Held-out Tail PPL|Train MBPP Pass@32|
|-|:-:|:-:|:-:|:-:|:-:|:-:|:-:|:-:|
|**`t=0 Base` ($\pi_0$)**|78.60%|93.16%|**94.51%** (155/164)|2.482|0.1089 (—)|**0.4451**|—|86.90%|
|`t=1 naive`|77.40%|92.75%|93.29% (153/164)|2.933|0.1103|—|1.4680|86.90%|
|`t=2 naive`|77.71%|92.90%|93.90% (154/164)|2.945|0.1094|—|1.4802|86.10%|
|`t=3 naive`|77.59%|93.02%|94.51% (155/164)|2.866|0.1020|0.4491|1.4740|**85.83%**|
|**`t=3 naive + WiSE 0.5`**|77.90%|92.80%|**93.90%** (154/164)|2.860|0.1053|**0.4468**|—|—|
|`t=1 top1`|77.19%|92.41%|93.29% (153/164)|2.890|0.1104|—|1.4484|86.90%|
|`t=2 top1`|77.15%|92.28%|93.29% (153/164)|2.957|0.0858|—|1.4364|88.24%|
|`t=3 top1`|77.48%|92.02%|92.68% (152/164)|2.890|0.0808|0.4007|1.4333|88.50%|
|**`t=3 top1 + WiSE 0.5`**|77.74%|92.78%|**94.51%** (155/164)|2.927|0.0892|**0.4091**|—|—|
|`t=4 top1`|77.74%|91.80%|92.68% (152/164)|2.909|0.0800|—|1.4285|88.77%|
|`t=5 top1`|78.14%|92.13%|93.29% (153/164)|2.835|0.0809 (**-25.7%**)|0.4025|1.4495|87.97%|
|**`t=5 top1 + WiSE 0.5`**|77.57%|92.53%|**93.29%** (153/164)|2.817|0.0903 (-17.1%)|**0.4137**|—|—|
|`t=1 mirror`|78.41%|92.26%|93.29% (153/164)|2.841|0.1126|—|1.4594|86.90%|
|`t=2 mirror`|78.20%|92.47%|93.29% (153/164)|2.787|0.1048|—|1.4610|87.70%|
|`t=3 mirror`|77.61%|92.11%|93.29% (153/164)|2.780|0.1039|0.4534|1.4462|89.30%|
|**`t=3 mirror + WiSE 0.5`**|77.88%|92.52%|**93.90%** (154/164)|2.829|0.1090|**0.4498**|—|—|
|`t=4 mirror`|77.61%|92.14%|93.29% (153/164)|2.866|0.1058|—|1.4454|89.04%|
|`t=5 mirror`|77.80%|91.51%|92.07% (151/164)|2.927|0.1036 (-4.9%)|0.4578|1.4435|88.77%|
|**`t=5 mirror + WiSE 0.5`**|**78.20%**|**92.47%**|**93.29%** (153/164)|2.823|**0.1087 (-0.2%)**|**0.4535**|—|—|

**Mechanistic Observations on Python:**

* By $t=5$, `top1` loses **`-25.7%`** of its raw `valid_d3` (`0.1089` $\to$ `0.0809`) and drops in `fixed_d3` (`0.4451` $\to$ `0.4025`), whereas `mirror + WiSE 0.5` preserves `valid_d3` almost bit-for-bit (**`-0.2%`**, `0.1087`) and slightly increases `fixed_d3` (`0.4535`).
* On `MBPP` training prompts, verified arms (`top1` and `mirror`) steadily improve $\text{Pass@}32$ over `Base` (`86.90%` $\to$ `88.50%` and `89.30%` at $t=3$), while unfiltered `naive` drifts downward (`85.83%`).
* Nevertheless, on held-out `HumanEval`, `top1 + WiSE 0.5` and `mirror + WiSE 0.5` at $t=5$ converge to the exact same **`93.29%` ($153/164$)** $\text{Pass@}32$ score—directly falsifying Hypothesis H1.

### 4.3. Preregistered `WiSE-FT 0.5` Fair Comparison & Discordant McNemar Analysis

Prior to launching the 5 GPU evaluation jobs (`118.14 min`, $0$ training) for the preregistered fair test, a CPU calibration gate verified that our Exact Hurlbert Rarefaction implementation reproduced previously logged diagnostic scores within $< 7 \times 10^{-4}$ (`math gen3`: `0.6330` vs. `0.632868`, $|\text{diff}| = 0.000132$; `python gen3`: `0.4494` vs. `0.449772`, $|\text{diff}| = 0.000372$; `python gen5`: `0.4528` vs. `0.453455`, $|\text{diff}| = 0.000655$).

**Table 3A:** Preregistered Fair Comparison results with `WiSE-FT 0.5` applied symmetrically to both arms (decision threshold $\Delta_{\text{fixed_d3}} = 0.015$, Jackknife $K = 20$, $df = 19$).

|Endpoint (Role)|Baseline (with `WiSE 0.5`)|`fixed_d3` (`Mirror` vs. Baseline)|Difference (`95% Jackknife CI`, SE, $p$)|$\Delta\text{Pass@}32$ (`95% CI`, McNemar $p$)|$\Delta\text{Pass@}1$ (`95% CI`)|Component Verdict|
|-|-|:-:|:-:|:-:|:-:|-|
|**Math `t=3`** *(Primary)*|`top1 + WiSE 0.5`|`0.6329` vs `0.6138`|**`+0.0191`** (`[+0.0156, +0.0227]`, SE `0.0017`, $p < 10^{-6}$)|`+0.50 pp` (`[-2.00, +3.00]`, $p=1.000$)|`-0.22 pp` (`[-0.97, +0.53]`)|Passes vs. `top1`|
|**Math `t=3`** *(Primary)*|`naive + WiSE 0.5`|`0.6329` vs `0.6263`|**`+0.0065`** (`[+0.0036, +0.0095]`, SE `0.0014`, $p = 0.00015$)|`+2.00 pp` (`[-0.50, +5.00]`, $p=0.289$)|`-0.14 pp` (`[-1.27, +0.97]`)|Below `0.015` $\to$ **`SMALL_OR_UNCLEAR`**|
|**Python `t=3`** *(Primary)*|`top1 + WiSE 0.5`|`0.4498` vs `0.4091`|**`+0.0406`** (`[+0.0347, +0.0465]`, SE `0.0028`, $p < 10^{-6}$)|`-0.61 pp` (`[-3.05, +1.22]`, $p=1.000$)|`+0.13 pp` (`[-0.57, +0.88]`)|Passes vs. `top1`|
|**Python `t=3`** *(Primary)*|`naive + WiSE 0.5`|`0.4498` vs `0.4468`|**`+0.0030`** (`[+0.0010, +0.0049]`, SE `0.0009`, $p = 0.0048$)|`0.00 pp` (`[0.00, 0.00]`, $p=1.000$)|`-0.02 pp` (`[-0.76, +0.72]`)|Below `0.015` $\to$ **`SMALL_OR_UNCLEAR`**|
|**Python `t=5`** *(Auxiliary)*|`top1 + WiSE 0.5`|`0.4535` vs `0.4137`|**`+0.0398`** (`[+0.0345, +0.0451]`, SE `0.0025`, $p < 10^{-6}$)|`0.00 pp` (`[-1.83, +1.83]`, $p=1.000$)|`+0.63 pp` (`[-0.36, +1.66]`)|`MIRROR_HAS_INDEPENDENT_VALUE` *(vs. `top1`)*|

To ensure aggregate $\text{Pass@}32$ averages do not mask problem-level turnover, Table 3B reports exact two-sided McNemar tests on binary problem solvability ($c_i \ge 1$ valid completion out of $32$ draws) across all $17$ pairwise comparisons. Under convention **`Arm A vs. Arm B`**, $b$ counts problems solved exclusively by A and $c$ counts problems solved exclusively by B.

**Table 3B:** Complete discordant-pair McNemar $(b, c)$ breakdown on Math ($200$ problems) and Python ($164$ problems).

|Domain & Generation|Pairwise Comparison (`Arm A` vs. `Arm B`)|Solved Count (`A` vs. `B`)|Discordant Pairs $(b, c)$|Exact 2-Sided McNemar $p$|
|-|-|:-:|:-:|:-:|
|**Math `t=3`**|`mirror` vs `top1`|172 vs 173 (/200)|`(1, 2)`|`1.0000`|
|**Math `t=3`**|`mirror` vs `naive`|172 vs 168 (/200)|`(6, 2)`|`0.2891`|
|**Math `t=3`**|`mirror + WiSE 0.5` vs `top1` *(no WiSE)*|172 vs 173 (/200)|`(2, 3)`|`1.0000`|
|**Math `t=3`**|`mirror + WiSE 0.5` vs `naive` *(no WiSE)*|172 vs 168 (/200)|`(6, 2)`|`0.2891`|
|**Math `t=3`**|`mirror + WiSE 0.5` vs `mirror`|172 vs 172 (/200)|`(3, 3)`|`1.0000`|
|**Math `t=3` *(Fair)***|**`mirror + WiSE 0.5` vs `top1 + WiSE 0.5`**|**172 vs 171 (/200)**|**`(4, 3)`**|**`1.0000`**|
|**Math `t=3` *(Fair)***|**`mirror + WiSE 0.5` vs `naive + WiSE 0.5`**|**172 vs 168 (/200)**|**`(6, 2)`**|**`0.2891`**|
|**Python `t=3`**|`mirror` vs `top1`|153 vs 152 (/164)|`(1, 0)`|`1.0000`|
|**Python `t=3`**|`mirror` vs `naive`|153 vs 155 (/164)|`(0, 2)`|`0.5000`|
|**Python `t=3`**|`mirror + WiSE 0.5` vs `top1` *(no WiSE)*|154 vs 152 (/164)|`(3, 1)`|`0.6250`|
|**Python `t=3`**|`mirror + WiSE 0.5` vs `naive` *(no WiSE)*|154 vs 155 (/164)|`(0, 1)`|`1.0000`|
|**Python `t=3`**|`mirror + WiSE 0.5` vs `mirror`|154 vs 153 (/164)|`(2, 1)`|`1.0000`|
|**Python `t=3` *(Fair)***|**`mirror + WiSE 0.5` vs `top1 + WiSE 0.5`**|**154 vs 155 (/164)**|**`(1, 2)`**|**`1.0000`**|
|**Python `t=3` *(Fair)***|**`mirror + WiSE 0.5` vs `naive + WiSE 0.5`**|**154 vs 154 (/164)**|**`(0, 0)`**|**`1.0000`**|
|**Python `t=5`**|`mirror` vs `top1`|151 vs 153 (/164)|`(0, 2)`|`0.5000`|
|**Python `t=5`**|`mirror + WiSE 0.5` vs `top1` *(no WiSE)*|153 vs 153 (/164)|`(1, 1)`|`1.0000`|
|**Python `t=5` *(Fair)***|**`mirror + WiSE 0.5` vs `top1 + WiSE 0.5`**|**153 vs 153 (/164)**|**`(1, 1)`**|**`1.0000`**|

Table 3B leaves no ambiguity: on Python `t=3`, the $154/164$ problems solved by `mirror + WiSE 0.5` and `naive + WiSE 0.5` match problem-for-problem (`(b, c) = (0, 0)`), and at Python `t=5`, `mirror + WiSE 0.5` and `top1 + WiSE 0.5` differ by exactly one swapped problem (`(1, 1)`).

---

## 5. Mechanistic Discussion: Why Does Low-Rank QLoRA Resist $\text{Pass@}32$ Collapse?

The coexistence of sharp surface diversity contraction under `Verified Top-1` (`-25.7%` raw `valid_d3` at Python $t=5$, steep `fixed_d3` drops across both domains) alongside complete stability in $\text{Pass@}32$ can be explained by three structural properties of the regime:

1. **Structural Anchoring via Frozen Backbones & Low-Rank Reset-from-Base Updates:** Classical *Model Collapse* studies typically perform *continual full-parameter fine-tuning* ($\theta^{(t-1)} \to \theta^{(t)}$ across all weights). In contrast, our setup freezes $100\%$ of the 4-bit base weights and fits a fresh rank-$16$ perturbation ($\sim 0.52\%$ of parameters) for $2$ epochs from $\pi_{\text{base}}$ at each generation. While a rank-$16$ subspace easily steers surface formatting toward terse $y^+$ templates (compressing 3-gram diversity), it lacks the representational capacity to overwrite core mathematical and algorithmic circuits embedded across the frozen backbone.
2. **Error-Amplification Blocking via $100\%$ Deterministic Verifiers:** Under unverified `Naive` self-training, hallucinated completions gradually accumulate (reflected in `naive` training-set `MBPP` $\text{Pass@}32$ slipping from `86.90%` to `85.83%`). Conversely, an exact deterministic verifier guarantees zero false-positive gradient updates under `Verified Top-1`—narrowing *stylistic realization* without corrupting *deductive validity*.
3. **Convergence of `Naive + WiSE 0.5` and `Mirror + WiSE 0.5`:** Because `Naive` samples single completions randomly at $T = 0.8$ without greedy $\arg\max \bar{\ell}$ filtering, it naturally preserves the base model's lexical variance. On a strong instruction-tuned backbone where base $\text{Pass@}1$ is already high (`65.2%` on Math and `78.6%` on Python), most random draws are valid, and interpolating halfway back to the base model via `WiSE-FT 0.5` ($\alpha = 0.5$) suppresses residual noise from unverified errors—allowing `Naive + WiSE 0.5` to approach `Mirror + WiSE 0.5` diversity without incurring Top-$64$ Forward KL caching overhead.

---

## 6. Wall-Clock Runtime & Compute-Unit Audit

For reproducibility on personal research budgets (Google Colab Pro NVIDIA L4, empirically metered at `2.73 CU/hour`), Table 4 reports all wall-clock durations recorded in the experiment JSON logs.

**Table 4:** Wall-clock runtime and Colab Compute Unit (CU) audit across experimental phases.

|Execution Phase / Job|Scope|Recorded Duration|Metered CU (`2.73/h`)|Source Artifact|
|-|-|:-:|:-:|-|
|**Phase 0.5 — Smoke Test**|`Countdown` (`top1` vs `mirror`, $t = 0 \dots 1$)|37.32 min|1.70 CU|Phase 0.5 Log|
|**Phase 1 — Math *(final resume)***|Final resumed run (`summary.elapsed_min`)\*|27.68 min|1.26 CU|`phase1_math_FINAL_report.json`|
|**Phase 2 — Python (`Base`)**|`t=0 Base` sampling & verification (train + test)|31.66 min|1.44 CU|`python_gen0_report.json`|
|**Phase 2 — Python (`top1`)**|`t=1..3` full loop ($\sim 15.84\text{ min/gen}$)|47.53 min|2.16 CU|`python_top1_report.json`|
|**Phase 2 — Python (`mirror`)**|`t=1..3` full loop ($\sim 22.06\text{ min/gen}$, incl. KL cache)|66.17 min|3.01 CU|`python_mirror_vs_top1_report.json`|
|**Phase 2 — Python (`naive`)**|`t=1..3` full loop ($\sim 17.52\text{ min/gen}$)|52.55 min|2.39 CU|`python_3arms_report.json`|
|**Phase 2 — Python *(extension)***|`top1` ($t=4..5$) + `mirror` ($t=4..5$) + `WiSE 0.5` eval|92.83 min|4.22 CU|`python_t5_top1_vs_mirror_report.json`|
|**Statistical Diagnostics (CPU)**|Exact `fixed_d3` & paired stats (`step1_diagnostics`)|0.68 min|0.03 CU|`step1_diagnostics_report.json`|
|**Preregistered `WiSE 0.5` Fair Test**|**Total across $5$ evaluation jobs ($0$ training)**|**118.14 min**|**5.38 CU**|`wise0p5_preregistered_fair_test.json`|
|↳ `math_t3_top1_wise0p5`|Math $200$-problem evaluation ($K=32$)|27.50 min|1.25 CU|`wise0p5_preregistered_fair_test.json`|
|↳ `math_t3_naive_wise0p5`|Math $200$-problem evaluation ($K=32$)|24.13 min|1.10 CU|`wise0p5_preregistered_fair_test.json`|
|↳ `python_t3_top1_wise0p5`|Python $164$-problem evaluation ($K=32$)|21.84 min|0.99 CU|`wise0p5_preregistered_fair_test.json`|
|↳ `python_t3_naive_wise0p5`|Python $164$-problem evaluation ($K=32$)|22.41 min|1.02 CU|`wise0p5_preregistered_fair_test.json`|
|↳ `python_t5_top1_wise0p5`|Python $164$-problem evaluation ($K=32$)|21.79 min|0.99 CU|`wise0p5_preregistered_fair_test.json`|

*\*Logging transparency note:* Because the auto-resume orchestrator in `v3/run_pipeline.py` overwrites `summary.elapsed_min` with the wall-clock duration of the final resumed invocation, `phase1_math_FINAL_report.json` records only the final completion segment (`27.68 min`) rather than cumulative Phase 1 Math runtime across earlier `t=0..2` sessions. On uninterrupted Python `t=1..3` runs, `Mirror`'s exact per-generation overhead (from Top-$64$ reference caching and multi-tail sequences) is $+\sim 6.2\text{ min/generation}$ ($+39\%$) over `Verified Top-1`.

---

## 7. Scope & Scientific Limitations

Citations or downstream extensions of this boundary study should account for five explicit limitations:

1. **Single Backbone Family & Single Training Seed:** All experiments were conducted on `Qwen2.5-7B-Instruct` under `seed = 42`. Dynamics may differ on weaker base models with flatter initial distributions or lower baseline $\text{Pass@}1$.
2. **Specificity to `Reset-from-Base QLoRA` + Deterministic Verifiers:** The absence of $\text{Pass@}32$ collapse applies specifically to low-rank adapters reset to a frozen base model under $100\%$ exact verifiers. This **does not** refute *Model Collapse* in continual full-parameter fine-tuning or open-ended generation governed by learned reward models / *LLM-as-a-Judge*.
3. **Surface Nature of `fixed_d3`:** While Exact Hurlbert Rarefaction ($50{,}000$ 3-grams) eliminates sample-size bias, it remains a surface lexical-syntactic diversity metric and does not automatically equate to deep algorithmic diversity or out-of-distribution constraint adaptability.
4. **Baseline Scope at Generation $t=5$:** The `naive` arm was terminated at $t=3$ per the primary schedule; consequently, Python $t=5$ compares `mirror` directly against `top1` only and is designated strictly as an auxiliary endpoint.
5. **Scope of Lexical Overlap Auditing:** Confirming `Jaccard < 0.55` (`max = 0.3617`) rules out surface lexical duplication between `MBPP` and `HumanEval`, but cannot guarantee $0\%$ underlying algorithmic similarity or pretraining contamination in the provider's base checkpoint.

---

## 8. Conclusion & Practical Recommendations

Our `v3.0-exp` empirical audit confirms that **Mirror Conservation** performs its intended distributional mechanism: it reliably protects generative diversity and tail coverage (`Held-out Tail PPL`, `fixed_d3`) against the mode contraction of `Verified Top-1` ($p < 10^{-6}$), above and beyond `WiSE-FT 0.5` weight interpolation. Under preregistered fair testing, however, this diversity preservation **does not translate into superior problem-solving capability ($\text{Pass@}32$, $\text{Pass@}1$)** because **frozen 4-bit backbones + low-rank QLoRA + deterministic verifiers** inherently resist multi-sample capability collapse across $5$ recursive generations.

We distill two actionable methodological guidelines for compute-constrained empirical LLM research:

1. **Mandatory Baseline Collapse Pre-Check:** Before engineering or training anti-collapse objectives, verify empirically that the simplest baseline (`Verified Top-1` or base model) **actually degrades by $\ge 3\text{–}5$ percentage points** on the target capability metric. Avoid building rescue mechanisms in regimes where frozen backbones already provide strong structural stability.
2. **Symmetric Weight Interpolation & Exact Rarefaction:** Self-training diversity studies on LoRA adapters should apply `WiSE-FT` symmetrically across all baseline arms (including `Naive` and `Top-1`) and replace raw corpus-pooled `distinct-n` ratios with **Exact Hurlbert Rarefaction + Delete-1-Group Jackknife** to separate genuine distributional preservation from sequence-length artifacts.
