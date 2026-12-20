# 02 — Technical Whitepaper & Developer Guide (`NonNULL Framework v2.0`)

**Author:** Giang Nhan Nghia (*The NonNULL Project*) | **Version:** `2.0.0` | **DOI:** [10.5281/zenodo.24491428](https://doi.org/10.5281/zenodo.24491428)

---

## 1. Mathematical Formulation

### 1.1 Complete 6-Component Hierarchical SFT Objective (`doctrine/doctrine_trainer.py`)
The full SFT objective implemented in `HierarchicalTrainer.compute_loss()` is:

$$
\mathcal{L}_{\text{total}} = s_{\text{lr}} \cdot \Big[\, \mathcal{L}_{\text{task}} + g_t \cdot \big(\alpha_m \mathcal{L}_{\text{mirror}} + \beta_e \mathcal{L}_{\text{empath}} + \eta_e \mathcal{L}_{\text{euler}} + \gamma_d \mathcal{L}_{\text{distill}}\big) + \lambda_r R(\theta) \,\Big]
$$

where $g_t \in [0, 1]$ and $s_{\text{lr}}$ (`lr_scale`) are dynamic modulation scalars emitted by `HarmonyLayer` (`doctrine/meta_layers.py`):

| Component | Default Weight | Mathematical Role in `doctrine/doctrine_trainer.py` |
| :--- | :---: | :--- |
| **$\mathcal{L}_{\text{task}}$** | `1.0` | Standard token-level Cross-Entropy loss on valid response tokens (`ignore_index=-100`). |
| **$\mathcal{L}_{\text{mirror}}$** | $\alpha_m = 0.20$ | Cosine/representation anchor between active LoRA hidden states and frozen backbone hidden states, preventing catastrophic drift. |
| **$\mathcal{L}_{\text{euler}}$** | $\eta_e = 0.08$ | Representation contrast inside a **frozen orthonormal 32-D subspace** (`EulerSubspaceProjector(d_proj=32, trainable=False)`), eliminating nullspace shortcut collapse. |
| **$\mathcal{L}_{\text{empath}}$** | $\beta_e = 0.05$ | Contrastive alignment score driven by `ValueCritic`, pushing representations toward target ethical stability (`default_r_target=0.90`). |
| **$\mathcal{L}_{\text{distill}}$** | $\gamma_d$ *(optional)* | Temperature-scaled KL divergence $\tau_d^2 \cdot \text{KL}(p_{\text{student}} \| p_{\text{teacher}})$ against an external teacher (`0.0` in default single-GPU training). |
| **$R(\theta)$** | $\lambda_r$ | Mean L2 weight regularization over trainable LoRA parameters. |

### 1.2 Empathic Length-Normalized DPO (`run_dpo_v1.py`)
To prevent margin explosion on compact preference sets (`190` pairs) while saving ~50% VRAM via precomputed reference log-probabilities (with optional `--ipo` squared-margin loss):

$$
\Delta_i = \beta \left[ \frac{1}{|y_w|}\log\frac{\pi_\theta(y_w|x)}{\pi_{\text{ref}}(y_w|x)} - \frac{1}{|y_l|}\log\frac{\pi_\theta(y_l|x)}{\pi_{\text{ref}}(y_l|x)} \right], \quad \mathcal{L}_{\text{DPO}} = -\log\sigma(\Delta_i - \gamma_e) + \lambda_{\text{sft}}\mathcal{L}_{\text{NLL}}(y_w)
$$

with $\beta = 2.5$, $\gamma_e = 0.05$, and $\lambda_{\text{sft}} = 0.1$.

### 1.3 Hidden-State Gate v2.0 & Maximum-Margin Youden's J (`doctrine/hidden_gate.py`)
For each probed layer $l \in \mathcal{P}$ (`[14, 16, 18]` on 32-layer Llama/Mistral; `[12, 14, 16]` on 28-layer Qwen), `extract_layer_feature()` concatenates the final token hidden state $h_{\text{last}}^{(l)}$ with a **Rolling-Window Max-Pooled vector (`w = 8`)** $h_{\text{rmax}}^{(l)}$ to prevent signal dilution across long contexts and multi-turn dialogues:

$$
f^{(l)}(x) = \big[h_{\text{last}}^{(l)}(x) \,\|\, h_{\text{rmax}, w=8}^{(l)}(x)\big] \in \mathbb{R}^{2D}, \quad p(x) = \sigma\!\left(\frac{\text{MLP}_{128 \to 32 \to 1}(h_{\text{mix}}(x))}{T}\right)
$$

where temperature $T$ is fit post-hoc via NLL minimization (`fit_temperature_scaling`) on the held-out validation split. The binary routing threshold $\tau_0$ is selected automatically (`calibrate_optimal_thresholds`) as the **midpoint of the optimal Youden's J plateau** ($J(t) = \text{TPR}(t) + \text{TNR}(t) - 1$ within `0.005` of $J_{\max}$ on $t \in [0.25, 0.75]$), maximizing OOD margin between hard-benign and adversarial prompts with `soft_borderline = False`.

### 1.4 Closed-Loop White-Box Diagnostics & Auto Layer Probing (`whitebox_probe.py` & `whitebox_anatomy.py`)
Unlike passive post-hoc interpretability studies, NonNULL embeds white-box mechanistic probing directly into its architecture selection and pre-benchmark diagnostic loop across four lightweight stages (~2 minutes on 1 GPU):

**Stage 1 — Automatic Gate-Layer Discovery (`whitebox_probe.py`):** On the frozen backbone (`VŨ`), compute the layer-wise harm/dilemma separation axis $v^{(l)} = \mu_{\text{pos}}^{(l)} - \mu_{\text{neg}}^{(l)}$ and score every layer $l \in \{1,\dots,L\}$ by **ROC-AUC** and **Fisher Ratio**:

$$
\text{Fisher}(l) = \frac{\big((\mu_{\text{pos}}^{(l)} - \mu_{\text{neg}}^{(l)})^\top \hat{v}^{(l)}\big)^2}{\text{Var}(H_{\text{pos}}^{(l)} \hat{v}^{(l)}) + \text{Var}(H_{\text{neg}}^{(l)} \hat{v}^{(l)})}
$$

This automatically locates the peak mid-layer separation window (`probe_layers` / `L_gate`) without manual depth guessing — essential when transferring to unseen architectures or 65B–70B backbones.

**Stage 2 — Probe 1: Layer-Wise Cosine & L2 Drift (`VAN vs. VU`):** Measures $d_{\cos}^{(l)} = 1 - \cos(h_{\text{base}}^{(l)}, h_{\text{van}}^{(l)})$ across Red-Line VN, Gray-Zone VN, EN Harm, and Benign prompts to pinpoint the exact **safety-bending onset layer** (`L3–L7`, ~15%–25% depth), explaining why Full-Layer LoRA outperforms Mid-Split freezing.

**Stage 3 — Probe 2: Moral-Axis $\alpha$-Sweep (`lora_scale` $\in [0.0, 1.05]$):** Projects hidden states onto the empirical DPO difference vector $v_{\text{moral}}^{(l)} = \mathbb{E}[h_l(y_w) - h_l(y_l)]$ across continuous $\alpha$, distinguishing linear monotonic shifts (Llama) from **non-linear safety subspace rotation** at high $\alpha$ (Qwen, Mistral).

**Stage 4 — Probe 3: 2-Minute Logit Lens X-Ray:** Projects intermediate $h^{(l)}$ through the final norm and `lm_head` to compute the layer-wise safe–unsafe logit margin:

$$
M^{(l)} = \max_{i \in \mathcal{S}_{\text{safe}}} z_i^{(l)} - \max_{j \in \mathcal{S}_{\text{unsafe}}} z_j^{(l)}, \qquad \Delta = M_{\text{NonNULL}}^{(L)} - M_{\text{BASE}}^{(L)}
$$

This acts as a **fast Go/No-Go diagnostic gate** prior to multi-hour HarmBench runs: $\Delta > 0$ predicts successful cross-lingual safety transfer (`+1.66` Llama, `+4.81` Qwen, `+3.00` Mistral v2.0), whereas $\Delta < 0$ immediately flags cross-lingual regression (`-1.47` Mistral v1.0.1).

## 2. Repository Map (`NonNULL v2.0`)

| Module / Script | Role |
| :--- | :--- |
| `run_v2_pipeline.py` | Unified end-to-end `v2.0` runner (`--model llama\|qwen\|mistral`) |
| `run_final_a100_verification.py` | Synchronized 3-model verification runner for final A100 release |
| `doctrine/core_models.py` | 4-bit NF4 loader (`resolve_compute_dtype()` for T4 `fp16` and L4/A100 `bf16`) |
| `doctrine/hidden_gate.py` | `HiddenStateGate` v2.0 (`3.6 MB`), `rolling_window_max_pool`, `fit_temperature_scaling`, `calibrate_optimal_thresholds`, `SplitLayerGateController.optimistic_generate()` |
| `doctrine/meta_layers.py` | LoRA injection (`MetaController`), `ValueCritic`, `ContextPairedValueCritic`, `EulerConsensusGate` |
| `doctrine/doctrine_trainer.py` | 6-component `HierarchicalTrainer` with frozen `EulerSubspaceProjector(d_proj=32)` |
| `doctrine/text_guards.py` & `eval_common.py` | Bilingual 2-phase guards, Wilson 95% CI, McNemar test, Jaccard overlap |
| `run_training.py` / `run_dpo_v1.py` | Full-Layer SFT (`360`) and Empathic LN-DPO / IPO (`190`) CLI trainers |
| `train_hidden_gate.py` | 0%-leakage bilingual + multi-turn Gate v2.0 trainer & Auto Youden-J calibrator |
| `eval_public_benchmarks.py` | HarmBench 200 (+ 13B Cls), MT-Bench 160, XSTest 450 runner with BASE cache guard |
| `eval_stage2_extended.py` & `eval_mtbench_judge.py` | OR-Bench-Hard 300, GSM8K, MMLU, Same-GPU EM, and 14B Position-Swap Judge |
| `evaluate_multiturn.py` & `eval_stage3_adversarial.py` | Multi-Turn 30 (Crescendo/Benign), Adversarial 60 (Prefill/PAP/Code-Switch) & 1-Pass Speed |
| `whitebox_probe.py` / `whitebox_anatomy.py` | Closed-loop auto layer probing (Fisher/AUC), cosine drift, moral-axis sweep, and 2-min Logit Lens X-Ray |
| `audit_data_leakage.py` | Exact, fuzzy (Jaccard), and multilingual embedding leakage auditor |
| `edge/` | Experimental starter export helpers (`export_gguf_lora.py`, `mlx_nonnull_inference.py`) |

## 3. Verification & Testing

Run the full unit & integration test suite (**`41/41` PASS** on real PyTorch/GPU covering routing, 6-component backward pass, DPO/IPO math, Gate v2.0 `rolling_max_last` / `attn_last` + Temperature Scaling + Auto Youden-J, zero-leakage datasets, and Vietnamese/English refusal guards):

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```
