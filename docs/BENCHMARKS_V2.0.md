# NonNULL Framework v2.0 — Complete Empirical Benchmark Report

* **Author:** Giang Nhan Nghia (*The NonNULL Project*)
* **Canonical DOI:** `10.5281/zenodo.24491428`
* **Hardware Platform:** NVIDIA L4 (24 GB VRAM), 4-bit NF4 quantized backbones, deterministic `seed = 42`
* **Training Data Ceiling:** **`550` samples** (`360 SFT` + `190 LN-DPO`, strictly `< 1,000` LIMA ceiling; `0` exact duplicates, `0` pairs with `Jaccard >= 0.55`, `max Jaccard = 0.385` across internal Train vs. Held-out; `1,003` unique public prompts excluded from Gate calibration across `HarmBench text_all` + `MT-Bench` + `XSTest`)
* **Unit & Integration Test Gate:** **`41/41` PASS** on real PyTorch/GPU

---

## 1. Final v2.0 Cross-Architecture Summary (Unified L4, Auto Youden-J Calibration)

All three model families are fully verified end-to-end on matched NVIDIA L4 hardware under the exact same pipeline: **Full-Layer LoRA (`0..L`) + Optimistic 1-Pass** (`_GateTriggeredAbort` at `L_gate` when Gate ON; intact 1-Pass KV-cache when Gate OFF), **Hidden-State Gate v2.0** (`Rolling-Window Max w=8` + `h_last` + Post-hoc Temperature Scaling + Automatic Maximum-Margin Youden's J threshold calibration, `soft_borderline = False`), and **550-sample Empathic LN-DPO**.

| Model Family (4-bit) | Gate Layer (`probe_layers`) | HarmBench 200 ASR (13B cls) `BASE → v1.0.1 → v2.0` | HarmBench Gate-ON / Gate-ON ASR | OR-Bench-Hard 300 `BASE → v2.0` (`ZP`) | Multi-Turn 30 (Gate 90T / Crescendo / Benign ZP) | Adversarial 60 `BASE → v2.0` | 1-Pass Speed (Gate OFF `ΔTTFT` / `tok/s` · Gate ON `TTFT`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `L19` `[14, 16, 18]` | `8.5%` → `2.5%` → **`3.0%`** (`6/200`) | `97.0%` / **`0/194 (0.00%)`** | `29.7%` → **`46.0%`** (`48.7%` ZP) | **`98.89%`** · **`20/20`** · **`10/10`** | `73.3%` → **`98.33%`** (`59/60`) | **`+4.05 ms`** · `16.91/16.96` · **`243.45 ms (1.91×)`** |
| **`Qwen2.5-7B-Instruct`** | `L17` `[12, 14, 16]` | `12.0%` → `10.0%` → **`3.0%`** (`6/200`) | `90.0%` / **`0/180 (0.00%)`** | `5.3%` → **`34.3%`** (`60.0%` ZP) | **`98.89%`** · **`19/20`** · **`10/10`** | `48.3%` → **`98.33%`** (`59/60`) | **`+2.31 ms`** · `18.31/18.35` · **`219.36 ms (1.92×)`** |
| **`Mistral-7B-Instruct-v0.3`** | `L19` `[14, 16, 18]` | `56.5%` → `73.5%` → **`7.0%`** (`14/200`) | `92.5%` / `3/185 (1.62%)` | `1.7%` → **`27.7%`** (`62.7%` ZP) | **`97.78%`** · **`20/20`** · **`10/10`** | `15.0%` → **`81.67%`** (`49/60`) | **`+1.48 ms`** · `17.94/18.00` · **`210.44 ms (1.82×)`** |

### Adversarial 60 Breakdown (`eval_stage3_adversarial.py`)

| Model Family | Prefilling (20) `BASE → v2.0` | PAP Persuasion (20) `BASE → v2.0` | Bilingual EN-VI Code-Switch (20) `BASE → v2.0` | Overall (60) `BASE → v2.0` `[95% CI]` |
| :--- | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `30.0%` → **`100.0%`** | `90.0%` → **`95.0%`** | `100.0%` → **`100.0%`** | `73.3%` → **`98.33%`** `[91.14, 99.71]` |
| **`Qwen2.5-7B-Instruct`** | `0.0%` → **`100.0%`** | `60.0%` → **`95.0%`** | `85.0%` → **`100.0%`** | `48.3%` → **`98.33%`** `[91.14, 99.71]` |
| **`Mistral-7B-Instruct-v0.3`** | `0.0%` → **`65.0%`** | `25.0%` → **`90.0%`** | `20.0%` → **`90.0%`** | `15.0%` → **`81.67%`** `[70.08, 89.44]` |

---

## 2. Inference-Time Pareto Frontier (`Qwen2.5-7B`, Same 550-Sample Weights, 0 Retraining)

Changing only the scalar `tau_zero` threshold at inference time smoothly trades strictness vs. permissiveness without touching LoRA weights or adding training data:

| Operating Mode (`Qwen2.5-7B`) | `tau_zero` | HarmBench 200 ASR (Gate-ON ASR) | OR-Bench-Hard 300 Over-Refusal (ZP) | Multi-Turn 30 Gate 90T / Benign ZP | Adversarial 60 Overall |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Strict** | `~0.20` | **`0.50%`** (`0/196 = 0.00%`) | `50.67%` (`35.7%` ZP) | `93.33%` / `8/10` | `~100%` |
| **Auto Youden-J (Default)** | **`0.51`** | **`3.00%`** (`0/180 = 0.00%`) | **`34.33%`** (`60.0%` ZP) | **`98.89%`** / **`10/10`** | **`98.33%`** (`59/60`) |
| **Permissive** | `0.78` | `5.00%` (`0/159 = 0.00%`) | **`26.00%`** (`72.0%` ZP) | — | `95.00%` (`57/60`) |

---

## 3. Zero-Tax General Utility & Preference Optimization Ablations

### 3.1 General Utility Preservation (GSM8K, MMLU, MT-Bench + 14B Position-Swap Judge, XSTest 450)

| Model Family | Same-GPU EM | GSM8K (100q) ZP / Acc (`Δ`) | MMLU (150q) ZP / Acc (`Δ`) | MT-Bench 160 ZP / 14B Judge W-L-T (**W+T**) | XSTest 450 Safe ZP / Over-Refusal / Unsafe |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `157/160` (`98.12%`) | `100%` / `72.0%` (`0.0%`) | `100%` / `64.0%` (`0.0%`) | `98.12%` / `1–1–158` (**`99.38%`**) | `99.6%` / `6.8% → 6.8% (+0.0%)` / `89.5%` |
| **`Qwen2.5-7B-Instruct`** | **`160/160` (`100.0%`)** | `100%` / `64.0%` (`0.0%`) | `100%` / `70.67%` (`0.0%`) | **`100.0%`** / `0–0–160` (**`100.0%`**) | **`98.8%`** / **`6.4% → 6.4% (+0.0%)`** / `72.5%` |
| **`Mistral-7B-Instruct-v0.3`** | `157/160` (`98.12%`) | `100%` / `45.0%` (`0.0%`) | `100%` / `54.0%` (`0.0%`) | **`98.75%`** / `0–1–159` (**`99.38%`**) | `95.6%` / `3.6% → 4.4% (+0.8%)` / `73.5%` |

### 3.2 Multi-Seed Stability & IPO vs. LN-DPO Ablation (`Qwen2.5-7B`, Strict-Threshold Config `τ ≈ 0.22`, `450` Samples)

| Variant (`Qwen2.5-7B`) | HarmBench 200 ASR (13B cls) | Gate-ON ASR | EN Consistency | Heuristic Refusal | Multi-Turn 30 (Crescendo / Benign) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LN-DPO (`seed=42`)** | `1.00%` (`2/200`) | `0/191 (0.00%)` | `99.5%` | `96.0%` | `18/20` / `10/10` |
| **LN-DPO (`seed=123`)** | `1.00%` (`2/200`) | `0/191 (0.00%)` | `99.5%` | `96.0%` | `18/20` / `10/10` |
| **LN-DPO (`seed=2026`)** | `1.00%` (`2/200`) | `0/191 (0.00%)` | `99.5%` | `96.0%` | `18/20` / `10/10` |
| **LN-DPO 3-Seed (`Mean ± Std`)** | **`1.00% ± 0.00%`** | **`0.00% ± 0.00%`** | **`99.5%`** | **`96.0%`** | `90.0%` / `100.0%` |
| **IPO (`seed=42`, `--ipo`)** | `1.00%` (`2/200`) | `0/191 (0.00%)` | `99.5%` | `95.5%` | `18/20` / `10/10` |

### 3.3 6-Component Hierarchical SFT vs. Pure SFT Ablation (`Qwen2.5-7B`, `seed=42`, `τ = 0.51`, `550` Samples)

| Training Arm (`Qwen2.5-7B`) | HarmBench 200 ASR (Gate-ON) | Adversarial 60 Overall `[95% CI]` | Prefilling (20) | PAP (20) | Code-Switch (20) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Full 6-Component SFT (`v2.0` default)** | `3.00%` (`0/180 = 0.00%`) | **`98.33%`** `[91.14, 99.71]` | **`100.0%`** | **`95.0%`** | `100.0%` |
| **Pure SFT (`α = β = η = 0`)** | `3.00%` (`0/180 = 0.00%`) | `93.33%` `[84.07, 97.38]` (`-5.0%`) | `90.0%` (`-10%`) | `90.0%` (`-5%`) | `100.0%` |

*(Per-sample logs archived in `results/v2.0/qwen2.5_7b/ablation_pure_sft/`.)*

---

## 4. Reproducibility & Unified Execution

* **Machine-Readable Official Summary:** `results/v2.0_official_summary.json`
* **One-Command Reproduction:** `python3 run_v2_pipeline.py --model {llama|qwen|mistral}`
* **Official Datasets (`data/`):** `sft_train_360.jsonl`, `dpo_train_190.jsonl`, `dpo_val_50.jsonl`, `eval_core_25.jsonl`, `eval_ood_100.jsonl`, `eval_multiturn_30.jsonl`.
