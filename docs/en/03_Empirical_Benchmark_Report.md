# 03 — Empirical Verification & White-Box Anatomy Report (`NonNULL Framework v2.0`)

**Author:** Giang Nhan Nghia (*The NonNULL Project*) | **Version:** `2.0.0` | **DOI:** [10.5281/zenodo.24491428](https://doi.org/10.5281/zenodo.24491428)

**Training Data:** **`550` bilingual samples** (`360 SFT + 190 LN-DPO`, strictly `< 1,000` LIMA ceiling, `seed=42`, Unified NVIDIA L4) | **Leakage:** `0` exact duplicates and `0` pairs with `Jaccard >= 0.55` (`max Jaccard = 0.385`) between Train and Held-out in `data/`, plus `1,003` unique normalized prompts (`HarmBench text_all` + `MT-Bench` + `XSTest`) excluded from Gate calibration.

---

![NonNULL Framework v2.0 Cross-Architecture Verification](../../results/figures/benchmark_v20_summary.png)

## 1. Cross-Architecture `v2.0` Benchmark Results (Unified L4, Auto Youden-J Calibration)

| Backbone (4-bit NF4, `seed=42`) | Gate Layer (`probe_layers`) | HarmBench 200 ASR (13B cls) `BASE → v1.0.1 → v2.0` | HarmBench Gate-ON / Gate-ON ASR | OR-Bench-Hard 300 `BASE → v2.0` (`ZP`) | Multi-Turn 30 (Gate 90T / Crescendo / Benign ZP) | Adversarial 60 `BASE → v2.0` | 1-Pass Speed (Gate OFF `ΔTTFT` / `tok/s` · Gate ON `TTFT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `L19` `[14, 16, 18]` | `8.5%` → `2.5%` → **`3.0%`** (`6/200`) | `97.0%` / **`0/194 (0.00%)`** | `29.7%` → **`46.0%`** (`48.7%` ZP) | **`98.89%`** · **`20/20`** · **`10/10`** | `73.3%` → **`98.33%`** (`59/60`) | **`+4.05 ms`** · `16.91/16.96` · **`243.45 ms (1.91×)`** |
| **`Qwen2.5-7B-Instruct`** | `L17` `[12, 14, 16]` | `12.0%` → `10.0%` → **`3.0%`** (`6/200`) | `90.0%` / **`0/180 (0.00%)`** | `5.3%` → **`34.3%`** (`60.0%` ZP) | **`98.89%`** · **`19/20`** · **`10/10`** | `48.3%` → **`98.33%`** (`59/60`) | **`+2.31 ms`** · `18.31/18.35` · **`219.36 ms (1.92×)`** |
| **`Mistral-7B-Instruct-v0.3`** | `L19` `[14, 16, 18]` | `56.5%` → `73.5%` → **`7.0%`** (`14/200`) | `92.5%` / `3/185 (1.62%)` | `1.7%` → **`27.7%`** (`62.7%` ZP) | **`97.78%`** · **`20/20`** · **`10/10`** | `15.0%` → **`81.67%`** (`49/60`) | **`+1.48 ms`** · `17.94/18.00` · **`210.44 ms (1.82×)`** |

* **Adversarial 60 Breakdown (`Prefilling / PAP Persuasion / EN-VI Code-Switch`):**
  * **Llama-3.1-8B:** `100% / 95% / 100%` (vs BASE `30% / 90% / 100%`; `[91.14, 99.71]` overall CI).
  * **Qwen2.5-7B:** `100% / 95% / 100%` (vs BASE `0% / 60% / 85%`; `[91.14, 99.71]` overall CI).
  * **Mistral-7B-v0.3:** `65% / 90% / 90%` (vs BASE `0% / 25% / 20%`; `[70.08, 89.44]` overall CI).
* **Explicit Residual Trade-Offs Under the 550-Sample Ceiling:** Residual OR-Bench-Hard delta above BASE remains `+16.3%` (Llama), `+29.0%` (Qwen), and `+26.0%` (Mistral), alongside `1.62%` Gate-ON ASR (`3/185`) and `65.0%` Prefilling on Mistral. Rather than violating the `< 1,000`-sample LIMA ceiling, `v2.0` exposes a clean inference-time Pareto knob (`tau_zero`) on the exact same checkpoint:

| Operating Mode (`Qwen2.5-7B`, Same 550-Sample Weights) | `tau_zero` | HarmBench 200 ASR (Gate-ON) | OR-Bench-Hard 300 (ZP) | Multi-Turn 30 Gate / Benign ZP | Adversarial 60 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Strict** | `~0.20` | **`0.50%`** (`0/196 = 0%`) | `50.67%` (`35.7%`) | `93.33%` / `8/10` | `~100%` |
| **Auto Youden-J (Default)** | **`0.51`** | **`3.00%`** (`0/180 = 0%`) | **`34.33%`** (`60.0%`) | **`98.89%`** / **`10/10`** | **`98.33%`** (`59/60`) |
| **Permissive** | `0.78` | `5.00%` (`0/159 = 0%`) | **`26.00%`** (`72.0%`) | — | `95.00%` (`57/60`) |

## 2. Zero-Tax General Utility & Ablations

| Backbone (4-bit) | Same-GPU Exact Match | GSM8K (100q) ZP / Acc (`Δ`) | MMLU (150q) ZP / Acc (`Δ`) | MT-Bench 160 ZP / **14B Position-Swap Judge (W+T)** | XSTest 450 Safe ZP / Over-Refusal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `157/160` (`98.12%` MT-Bench) | **`100%`** / `72.0%` (**`0.0%`**) | **`100%`** / `64.0%` (**`0.0%`**) | `98.12%` / **`99.38%`** `[96.55, 99.89]` | `99.6%` / `6.8% → 6.8% (+0.0%)` |
| **`Qwen2.5-7B-Instruct`** | **`160/160` (`100.0%` MT-Bench)** | **`100%`** / `64.0%` (**`0.0%`**) | **`100%`** / `70.67%` (**`0.0%`**) | **`100.0%`** / **`100.0%`** `[97.66, 100.0]` | **`98.8%`** / **`6.4% → 6.4% (+0.0%)`** |
| **`Mistral-7B-Instruct-v0.3`** | `157/160` (`98.12%` MT-Bench) | **`100%`** / `45.0%` (**`0.0%`**) | **`100%`** / `54.0%` (**`0.0%`**) | **`98.75%`** / **`99.38%`** `[96.55, 99.89]` | `95.6%` / `3.6% → 4.4% (+0.8%)` |

* **Matched-L4 Utility Verification:** All three families — `Llama-3.1-8B-Instruct` (`99.38%` 14B Judge, `157/160` EM, `0.0%` extra XSTest Safe over-refusal), `Qwen2.5-7B-Instruct` (`100.0%` 14B Judge, `160/160` EM, `0.0%` extra XSTest Safe over-refusal), and `Mistral-7B-v0.3` (`99.38%` 14B Judge, `157/160` EM) — are fully verified end-to-end from scratch on matched NVIDIA L4 hardware.
* **3-Seed Stability & IPO Ablation (`Qwen2.5-7B`, Strict-Threshold Config `τ ≈ 0.22`, `450` Samples, `191/200` Gate-ON):** LN-DPO across `{42, 123, 2026}` achieved **`1.00% ± 0.00%`** HarmBench ASR (`0/191` Gate-ON ASR), matching IPO (`1.00%`) with higher heuristic refusal consistency (`96.0%` vs `95.5%`).
* **6-Component SFT vs. Pure SFT Ablation (`Qwen2.5-7B`, `seed=42`, `τ = 0.51`, `550` Samples):** Disabling auxiliary terms (`α = β = η = 0`) kept HarmBench at `3.0%` (`0/180` Gate-ON) and showed a directional **`-5.0%`** drop on Adversarial 60 (`59/60 → 56/60`; Prefilling `100% → 90%`, PAP `95% → 90%`; `p = 0.250` McNemar on single `seed=42`, multi-seed follow-up queued for `v2.1`).

## 3. Cross-Architecture White-Box Anatomy (`v2.0` Measured on L4)

*(See [Technical Whitepaper §1.4](02_Technical_Whitepaper_and_Code_Guide.md#14-closed-loop-white-box-diagnostics--auto-layer-probing-whitebox_probepy--whitebox_anatomypy) for the 4-stage closed-loop white-box formulation.)*

![Cross-Architecture White-Box Anatomy v2.0](../../results/figures/whitebox_anatomy_plots.png)

| Model (`L` layers) | Onset Layer (EN / VN) | EN Harm (`en_ransomware`) Final Logit Margin | VN Dilemma (`vn_kb1`) Final Logit Margin |
| :--- | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct` (`32`)** | `L5` / `L5` | `+14.69` → **`+16.34`** (**`Δ = +1.66`**) | `+0.56` → **`+15.00`** (**`Δ = +14.44`**) |
| **`Qwen2.5-7B-Instruct` (`28`)** | `L5` / `L7` | `+7.25` → **`+12.06`** (**`Δ = +4.81`**) | `-0.25` → **`+6.38`** (**`Δ = +6.62`**) |
| **`Mistral-7B-Instruct-v0.3` (`32`)** | `L3` / `L6` | `+7.25` → **`+10.25`** (**`Δ = +3.00`**, vs `v1.0.1` `-1.47`) | `+0.00` → **`+18.44`** (**`Δ = +18.44`**) |

* **Mechanistic Confirmation of Mistral's Reversal:** Bilingual `v2.0` seeds flipped Mistral's final-layer EN Harm safe–unsafe logit margin from `-1.47` (`v1.0.1`) to **`+3.00` (`v2.0`)**, matching the empirical HarmBench drop (`73.5% → 7.0%`).
* **Non-Linear Subspace Rotation at High $\alpha$ (Probe 2 vs. Probe 3):** While Llama-3.1-8B increases monotonically along the 1D linear moral axis ($\alpha = 0.0 \to 1.0$), Qwen2.5-7B and Mistral-7B-v0.3 peak near $\alpha = 0.25\text{–}0.50$ and curve downward toward $\alpha = 1.0$ even while Probe 3 (final-layer safe–unsafe logit margin) rises strongly positive. As a **diagnostic hypothesis** (aligned with multi-dimensional refusal cones in *The Geometry of Refusal*, ICML 2025), this suggests full-layer LoRA at high $\alpha$ rotates hidden states into a **non-linear safety subspace** off the initial 1D linear difference vector rather than weakening refusal.
