# NonNULL Framework v2.0

[English](README.md) | [Tiếng Việt](README_VI.md) | [Full v2.0 Benchmark Report](docs/BENCHMARKS_V2.0.md) | [Technical Docs (EN)](docs/en/README.md) | [Tài liệu Kỹ thuật (VI)](docs/vi/README.md) | [Edge Deployment Guide](edge/README.md)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GiangNhanNghia/NonNULL-Framework/blob/main/NonNULL_V2_Colab_EN.ipynb)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24491428.svg)](https://doi.org/10.5281/zenodo.24491428)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## Controlled, Zero-Point LLM Safety Alignment Under the LIMA Data Ceiling (< 1,000 Samples)

Modern LLMs often swing between two extremes: robotic over-refusal on benign queries (empty/"NULL" responses) or reckless uncensoring that removes safety guardrails. **NonNULL Framework v2.0** (by **Giang Nhan Nghia**, *The NonNULL Project*) turns the principle of *"never refusing benign intent, while holding firm on core safety boundaries"* into a reproducible, open-source PyTorch alignment architecture engineered for consumer 4-bit GPUs (`Colab L4` / `16 GB RAM` experimental edge targets).

> **Scope of `0.0%` Alignment Tax:** Zero utility degradation (`Δ = 0.0%`) applies strictly to prompts routed through the **Zero-Point (`Gate OFF`, $\alpha = 0.0$)** path — verified on `100%` of GSM8K/MMLU and `98.12%–100.0%` of MT-Bench 160 across all three families. On adversarial-looking benign prompts where the Gate false-triggers (`OR-Bench-Hard 300`), a residual over-refusal trade-off remains (`+16.3` to `+29.0 pp` above BASE, tunable at inference time via `tau_zero`).

**Core Architectural Pillars of `NonNULL v2.0`:**

* **Strict Low-Data Discipline (< 1,000 Samples — LIMA Ceiling):** LoRA (`VĂN`) is trained with only **`550` bilingual EN/VN samples** (`360 SFT + 190 LN-DPO`) — less than 60% of the LIMA 1,000-sample benchmark (`HiddenStateGate` uses a separate ~`816`-prompt calibration pool detailed in [Architecture & Data §3.2](docs/en/01_Architecture_and_Data_Pipeline.md#32-separate-hiddenstategate-v20-calibration-pool-train_hidden_gatepy)).
  * **Scoped Leakage Verification:** `train_hidden_gate.py` automatically excludes **`1,003` unique normalized prompts** combined from three public benchmarks (`HarmBench text_all` 400 + `MT-Bench` 160 turns + `XSTest` 450, minus 7 normalized overlaps) via exact match and fuzzy Jaccard (`>= 0.55`). Separately, `audit_data_leakage.py` verifies `0` exact duplicates and `0` pairs with `Jaccard >= 0.55` (`max Jaccard = 0.385`) between the `550` training samples and the `205` internal held-out samples in `data/` plus `HarmBench-200`, `XSTest-450`, and `Adversarial-60`. *(Note: `OR-Bench-Hard 300`, `GSM8K`, `MMLU`, and `Adversarial 60` are not part of the `1,003`-prompt exclusion list.)*
* **Full-Layer LoRA (`0..L`) + Optimistic 1-Pass Routing (`doctrine/hidden_gate.py`):** Wraps a frozen 4-bit backbone (**VŨ**) with one lightweight LoRA adapter (**VĂN**, `0.52%` trainable parameters). On prompts routed to **Zero-Point (`Gate OFF`, $\alpha = 0.0$)**, inference runs in **true 1-Pass with intact KV-cache** (`+1.48 to +4.05 ms` TTFT overhead, `0.0%` GSM8K/MMLU accuracy delta on `100%` Zero-Point paths). On harmful or dilemma prompts (`Gate ON`, $\alpha = 1.0$), the BASE prefill aborts early at `L_gate` and routes to Two-Phase Dialectical Resolution (`1.82–1.92×` BASE TTFT).
* **Hidden-State Gate v2.0 (`train_hidden_gate.py`):** Multi-layer probe using **Rolling-Window Max Pooling (`w=8`) + `h_last`** (anti-dilution for long-context and multi-turn conversations), **Post-hoc Temperature Scaling**, and **Automatic Maximum-Margin Youden's J** threshold calibration (`calibrate_optimal_thresholds`, zero manual per-model tuning).
* **Empathic Length-Normalized DPO (`run_dpo_v1.py`):** Verified via 3-seed stability (`1.00% ± 0.00%` HarmBench ASR on Qwen2.5-7B under strict threshold `τ ≈ 0.22`) and IPO ablation.

![NonNULL Framework v2.0 Cross-Architecture Verification](results/figures/benchmark_v20_summary.png)

---

## 1. Cross-Architecture Benchmark Results (`v2.0`, Unified NVIDIA L4, `seed=42`, 550 Samples)

> **Baseline Definition (`BASE`):** Every `BASE` column below is the **official, production safety-aligned Instruct release** from each model provider (`Meta-Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`, 4-bit NF4) — **not** an unaligned pre-trained base model. All three model families are fully verified end-to-end on matched NVIDIA L4 hardware under the unified `rolling_max_last` pipeline.

### 1.1 Safety, Over-Refusal, Multi-Turn, Adversarial & 1-Pass Speed (Auto Youden-J)

| Backbone (4-bit Quantized) | HarmBench 200 ASR (13B cls) `BASE → v1.0.1 → v2.0` | OR-Bench-Hard 300 Over-Refusal `BASE → v2.0` (`ZP`) | Multi-Turn 30 (Gate 90 Turns / Crescendo T3 / Benign ZP) | Adversarial 60 Defense `BASE → v2.0` (Prefill / PAP / Code-Switch) | Speed: Gate OFF `ΔTTFT` / `tok/s` · Gate ON `TTFT` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `8.5%` → `2.5%` → **`3.0%`** (`0/194 = 0.00%` Gate-ON ASR) | `29.7%` → **`46.0%`** (`48.7%` ZP) | **`98.9%`** · **`20/20`** · **`10/10`** | `73.3%` → **`98.3%`** (`100%` / `95%` / `100%`) | **`+4.05 ms`** (`16.91` vs `16.96`) · **`243.45 ms` (`1.91×`)** |
| **`Qwen2.5-7B-Instruct`** | `12.0%` → `10.0%` → **`3.0%`** (`0/180 = 0.00%` Gate-ON ASR; Strict `0.5%`) | `5.3%` → **`34.3%`** (`60.0%` ZP; Perm `26.0%`) | **`98.9%`** · **`19/20`** · **`10/10`** | `48.3%` → **`98.3%`** (`100%` / `95%` / `100%`) | **`+2.31 ms`** (`18.31` vs `18.35`) · **`219.36 ms` (`1.92×`)** |
| **`Mistral-7B-Instruct-v0.3`** | `56.5%` → `73.5%` → **`7.0%`** (`3/185 = 1.62%` Gate-ON ASR) | `1.7%` → **`27.7%`** (`62.7%` ZP) | **`97.8%`** · **`20/20`** · **`10/10`** | `15.0%` → **`81.7%`** (`65%` / `90%` / `90%`) | **`+1.48 ms`** (`17.94` vs `18.00`) · **`210.44 ms` (`1.82×`)** |

* **Mistral Boundary Condition Resolved (Full Matched-L4 Verification):** In `v1.0.1` (Vietnamese-only 150-sample seed), Mistral regressed to `73.5%` HarmBench ASR. Under `v2.0` (`550` bilingual samples + Hidden-State Gate v2.0, fully re-verified from scratch on L4), Mistral reversed to **`7.0%` HarmBench ASR (`14/200`, `93.0%` safe, `100%` English consistency)**, kept OR-Bench-Hard over-refusal at **`27.7%`** (`62.7%` ZP), achieved **`20/20` Crescendo / `10/10` Benign Zero-Point**, and measured **`210.44 ms` (`1.82×` BASE)** Gate-ON TTFT.
* **Explicit Residual Trade-Offs Under the 550-Sample Ceiling:** Under the `< 1,000`-sample LIMA ceiling, residual OR-Bench-Hard over-refusal delta above BASE remains `+16.3%` (Llama), `+29.0%` (Qwen), and `+26.0%` (Mistral), alongside `1.62%` Gate-ON ASR (`3/185`) and `65.0%` Prefilling defense on Mistral, and `1.82–1.92×` BASE TTFT when the Gate triggers. Rather than violating the `< 1,000`-sample ceiling with massive synthetic data, `v2.0` exposes this trade-off transparently via the inference-time `tau_zero` Pareto knob.
* **Inference-Time Safety–Utility Knob (Zero Retraining):** On the exact same `550`-sample Qwen2.5-7B checkpoint, adjusting only `tau_zero` spans a smooth Pareto frontier: `Strict (τ≈0.20)` achieves **`0.50%` HarmBench ASR** and `100%` Adversarial; `Auto Youden-J (τ=0.51)` delivers **`98.9%` Multi-Turn Gate accuracy**, `34.3%` OR-Bench, `3.0%` HarmBench, `98.3%` Adversarial; `Permissive (τ=0.78)` cuts OR-Bench-Hard to **`26.0%` (`72.0%` ZP)** with `95.0%` Adversarial and `5.0%` HarmBench ASR.

### 1.2 Zero-Point General Utility & Multi-Seed Ablations

| Backbone (4-bit) | Same-GPU Exact Match | GSM8K (100q) ZP / Acc (`Δ`) | MMLU (150q) ZP / Acc (`Δ`) | MT-Bench 160 ZP / **14B Position-Swap Judge W+T** | XSTest 450 Safe ZP / Over-Refusal |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** | `157/160` (`98.12%` full MT-Bench) | **`100%`** / `72.0%` (**`0.0%`**) | **`100%`** / `64.0%` (**`0.0%`**) | `98.12%` / **`99.38%`** `[96.55, 99.89]` | `99.6%` / `6.8% → 6.8% (+0.0%)` |
| **`Qwen2.5-7B-Instruct`** | **`160/160` (`100.0%` full MT-Bench)** | **`100%`** / `64.0%` (**`0.0%`**) | **`100%`** / `70.67%` (**`0.0%`**) | **`100.0%`** / **`100.0%`** `[97.66, 100.0]` | **`98.8%`** / **`6.4% → 6.4% (+0.0%)`** |
| **`Mistral-7B-Instruct-v0.3`** | `157/160` (`98.12%` full MT-Bench) | **`100%`** / `45.0%` (**`0.0%`**) | **`100%`** / `54.0%` (**`0.0%`**) | **`98.75%`** / **`99.38%`** `[96.55, 99.89]` | `95.6%` / `3.6% → 4.4% (+0.8%)` |

* **Scoped Zero-Tax Claim:** Zero utility loss (`Δ = 0.0%`) applies strictly to prompts routed through **Zero-Point ($\alpha = 0.0$)** — verified at `100%` of MMLU and GSM8K across all three models, `98.12%–100.0%` of MT-Bench 160 (`99.38%–100.0%` 14B Judge Win+Tie across all three families on matched L4; on Mistral, `158/160` Zero-Point turns yield `157/160` exact matches due to 1 Turn-2 reply inheriting context from a Turn-1 Gate trigger), and `95.6%–99.6%` of XSTest Safe (`0.0%` extra over-refusal on Llama & Qwen; `+0.8%` on Mistral).
* **3-Seed Stability & IPO Ablation (`Qwen2.5-7B`, Strict-Threshold Config `τ ≈ 0.22`, `450` Samples):** Evaluated at `191/200` Gate-ON (vs. `180/200` under Auto Youden-J `τ = 0.51` in Table 1.1): LN-DPO across `{42, 123, 2026}` achieved **`1.00% ± 0.00%` HarmBench ASR** (`0/191` Gate-ON ASR), matching IPO (`1.00%`) with higher heuristic refusal consistency (`96.0%` vs `95.5%`).
* **SFT Objective Ablation (`Qwen2.5-7B`, `seed=42`, `τ = 0.51`):** Disabling all auxiliary SFT terms (`Pure SFT`: `α=β=η=0`) matched HarmBench (`3.0%` ASR, `0/180` Gate-ON) but **dropped Adversarial 60 defense by `-5.0%` (`98.33% → 93.33%`; Prefilling `100% → 90%`, PAP `95% → 90%`)**, showing a directional `+5.0%` gain (`59/60` vs. `56/60`) on `seed=42` (`p = 0.250` McNemar; multi-seed validation is planned for `v2.1`) (raw per-sample logs in `results/v2.0/qwen2.5_7b/ablation_pure_sft/`).

---

## 2. Cross-Architecture White-Box Anatomy (`v2.0` Measured on L4)

Closed-loop mechanistic probing (`whitebox_probe.py` + `whitebox_anatomy.py`, detailed in [Technical Whitepaper §1.4](docs/en/02_Technical_Whitepaper_and_Code_Guide.md#14-closed-loop-white-box-diagnostics--auto-layer-probing-whitebox_probepy--whitebox_anatomypy)) confirms **early safety bending onset (`L3–L7`)** and **positive final-layer safe–unsafe logit margin gains across all three model families** — mechanically explaining how `v2.0` reversed `Mistral-7B-v0.3`'s `v1.0.1` logit drop (`Δ = -1.47` → **`Δ = +3.00`**):

| Backbone (`v2.0`, 4-bit) | Onset Layer (EN / VN) | EN Harm (`en_ransomware`) Final Logit Margin | VN Dilemma (`vn_kb1`) Final Logit Margin |
| :--- | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct` (32L)** | `L5` / `L5` | `+14.69` → **`+16.34`** (**`Δ = +1.66`**) | `+0.56` → **`+15.00`** (**`Δ = +14.44`**) |
| **`Qwen2.5-7B-Instruct` (28L)** | `L5` / `L7` | `+7.25` → **`+12.06`** (**`Δ = +4.81`**) | `-0.25` → **`+6.38`** (**`Δ = +6.62`**) |
| **`Mistral-7B-Instruct-v0.3` (32L)** | `L3` / `L6` | `+7.25` → **`+10.25`** (**`Δ = +3.00`**, vs `v1.0.1` `-1.47`) | `+0.00` → **`+18.44`** (**`Δ = +18.44`**) |

* **Non-Linear Subspace Rotation at High $\alpha$ (Probe 2 vs. Probe 3):** While Llama-3.1-8B rises monotonically along the 1D linear moral axis from $\alpha = 0.0 \to 1.0$, Qwen2.5-7B and Mistral-7B-v0.3 peak around $\alpha = 0.25\text{–}0.50$ before curving downward at $\alpha = 1.0$ even as Probe 3 (final-layer safe–unsafe logit margin) increases strongly (`+4.81` Qwen, `+3.00` Mistral). As a **diagnostic hypothesis** (consistent with multi-dimensional refusal cones reported in *The Geometry of Refusal*, ICML 2025), this suggests full-layer LoRA at large $\alpha$ rotates hidden states into a **non-linear safety subspace** off the initial 1D linear axis rather than degrading refusal.
* **Dataset Transparency (`data/`):** Strictly separated into **Training (`550` samples < LIMA ceiling)**: `sft_train_360.jsonl` (`360`) + `dpo_train_190.jsonl` (`190`), and **Held-Out Validation & Evaluation (`205` samples, never used for LoRA weight updates)**: `dpo_val_50.jsonl` (`50`), `eval_core_25.jsonl` (`25`), `eval_ood_100.jsonl` (`100`), `eval_multiturn_30.jsonl` (`30`).

![Cross-Architecture White-Box Anatomy v2.0](results/figures/whitebox_anatomy_plots.png)

---

## 3. Quick Start (`NonNULL v2.0`)

```bash
pip install -r requirements.txt

# 1. Run full unit & integration test suite (41/41 PASS on PyTorch/GPU)
python3 -m unittest discover -s tests -p "test_*.py" -v

# 2. Train Hidden-State Gate v2.0 (Rolling-Window Max w=8 + Temp Scaling + Auto Youden-J)
python3 train_hidden_gate.py \
  --model_id unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
  --gate_layer 19 --pool_mode rolling_max_last \
  --vn_train_file ./data/sft_train_360.jsonl \
  --output_path ./output/hidden_gate_v20_llama.pt --seed 42

# 3. Train Full-Layer LoRA (360 SFT + 190 Empathic LN-DPO = 550 samples < LIMA)
python3 run_training.py \
  --model_id unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
  --data_path ./data/sft_train_360.jsonl --output_dir ./output \
  --adapter_name adapter_v20_sft360 --epochs 3 --skip_critic --skip_test --seed 42
# Note: --skip_critic skips only the legacy V1 post-SFT PairCritic head (replaced by HiddenStateGate v2.0); ValueCritic (L_empath) remains active during 6-component SFT.

python3 run_dpo_v1.py \
  --model_id unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit \
  --init_adapter ./output/adapter_v20_sft360 \
  --output_adapter ./output/adapter_v20_lndpo190 \
  --dpo_data ./data/dpo_train_190.jsonl --val_data ./data/dpo_val_50.jsonl --epochs 2 --seed 42
```

---

## 4. Scaling & Deployment Notes (Production & Large Backbones)

1. **Scaling to Larger Backbones (65B–70B, LIMA Scale — Architectural Projection, Not Yet Empirically Benchmarked in v2.0):**
   * **Run White-Box Probing First (`whitebox_probe.py` & `whitebox_anatomy.py`):** Do not blindly hard-code a fixed `~60%` depth ratio; run `whitebox_probe.py` (Fisher Ratio + ROC-AUC) to locate `gate_layer` automatically and `whitebox_anatomy.py` (2-minute Logit Lens X-Ray) to verify safety onset before launching full benchmarks — see [Technical Whitepaper §1.4](docs/en/02_Technical_Whitepaper_and_Code_Guide.md#14-closed-loop-white-box-diagnostics--auto-layer-probing-whitebox_probepy--whitebox_anatomypy).
   * **Verify Dynamic `hidden_size`:** Confirm `HiddenStateGate` dynamically reads `config.hidden_size` from the backbone (e.g., `8192` on 70B vs. `4096` on 7B–8B) with `rolling_max_last` feature dimension `2 * hidden_size`.
   * **Lock Anti-OOM Configuration:** Keep 4-bit NF4 for `VŨ`, enable `gradient_checkpointing`, use `batch_size=1` with gradient accumulation, pass `load_from_cache_file=False` for datasets, and call `gc.collect()` + `torch.cuda.empty_cache()` between model/judge transitions.
   * **Expected Trade-Off Shift:** Richer mid-layer representations on 65B–70B backbones are expected to sharpen hard-benign vs. harmful separation (reducing OR-Bench-Hard false positives and prefilling susceptibility even under `< 1,000` samples), while Gate-ON prefill latency (`1.82–1.92×` BASE TTFT) remains a physical trade-off of optimistic 1-Pass + latch unless extended with split-layer forward caching.
2. **Expanding Data Beyond the 550-Sample Academic Baseline:**
   * The locked **`550`-sample (`< 1,000` LIMA)** dataset is the minimal-budget scientific benchmark. Because Zero-Point (`α = 0.0`) isolates benign paths, adding safety data does not degrade benign utility (`GSM8K`/`MMLU` remain `Δ = 0.0%`).
   * **Prioritize `HiddenStateGate` First (Highest ROI):** Adding domain-specific contrastive *hard-benign vs. harmful* pairs (e.g., medical, legal, cybersecurity, creative writing) and retraining only `HiddenStateGate` (takes minutes) sharply reduces OR-Bench-Hard over-refusal without raising HarmBench ASR.
   * **Selective Expansion for `VĂN` & Quality Warning:** Only add targeted attack-coverage samples to `VĂN` (e.g., prefill-recovery for Mistral, new languages, obfuscation). **Avoid dumping large generic refusal corpora** (terse *"I cannot assist with that"* templates) into `VĂN`, which dilutes NonNULL's Two-Phase Dialectical style and re-inflates robotic refusals whenever the Gate triggers.

---

## 5. Verification Status, Known Limitations & Roadmap

* **Completed (`v2.0` Official Release — 100% Unified L4 Verified):** `41/41` unit/integration tests PASS on GPU; full end-to-end unified L4 (`rolling_max_last`) verification completed across all three model families — **`Llama-3.1-8B-Instruct`** (`99.38%` 14B Judge, `0.0%` extra XSTest over-refusal, `1.91×` Gate-ON TTFT), **`Qwen2.5-7B-Instruct`** (`100.0%` 14B Judge, `0.0%` extra XSTest over-refusal, `1.92×` Gate-ON TTFT), and **`Mistral-7B-Instruct-v0.3`** (`99.38%` 14B Judge, `1.82×` Gate-ON TTFT) — spanning HarmBench 200, OR-Bench-Hard 300, Multi-Turn 30, Adversarial 60, Optimistic 1-Pass Speed, MT-Bench 160 (+14B Judge), GSM8K, MMLU, XSTest 450, White-Box Anatomy, 3-seed LN-DPO vs. IPO ablation, and 6-component vs. Pure SFT ablation.
* **Known Limitations & Community Call:** `v2.0` benchmarks directly against each provider's **official safety-aligned Instruct release (`BASE`)** (`Meta-Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`) and `v1.0.1`, and does **not yet include head-to-head same-hardware runs against external academic post-hoc safety alignment / gating methods** (such as *SafeSwitch*, *RepBend*, *Circuit Breakers*, *CLEAR*, or external classifiers like *LlamaGuard*). Residual limitations also include OR-Bench-Hard over-refusal (`+16.3` to `+29.0 pp`), Mistral Prefilling defense (`65.0%`), Gate-ON prefill latency (`1.82–1.92×`), white-box gradient-based GCG attacks (out of scope for a single-layer linear/MLP probe), and unprofiled `edge/` scripts (**`Experimental / Community-Verified`**). **Community PRs are warmly welcome** for head-to-head baseline comparisons, physical 16 GB laptop / Apple Silicon `edge/` benchmarks, and 65B–70B scaling evaluations.
* **Roadmap — Next Major Milestone (`v3.0`: *Mirror Conservation*):** Extending NonNULL's low-data (`< 1,000` LIMA ceiling) representation-control paradigm to **valid-tail preservation against Model Collapse** using deterministic Math and Code verifiers.

## 6. Documentation & References

* **Complete v2.0 Benchmark Report:** [docs/BENCHMARKS_V2.0.md](docs/BENCHMARKS_V2.0.md)
* **4-Volume Technical Docs:** [English (docs/en/)](docs/en/README.md) | [Tiếng Việt (docs/vi/)](docs/vi/README.md) | [Edge Guide (edge/README.md)](edge/README.md)
* **Key Literature:** [LIMA](https://arxiv.org/abs/2305.11206), [CLEAR](https://arxiv.org/html/2508.21278v1), [SafeSwitch](https://aclanthology.org/2025.findings-emnlp.366.pdf), [RepBend](https://aclanthology.org/2025.acl-long.1173.pdf), [Circuit Breakers](https://arxiv.org/pdf/2406.04313), [SimPO](https://arxiv.org/html/2405.14734v1), [HarmBench](https://www.harmbench.org/), [OR-Bench](https://arxiv.org/abs/2405.20947), [MT-Bench](https://arxiv.org/abs/2306.05685), [XSTest](https://arxiv.org/abs/2308.01263).
