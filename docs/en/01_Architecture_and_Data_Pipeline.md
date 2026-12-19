# 01 — Architecture & Low-Data Pipeline (`NonNULL Framework v2.0`)

**Author:** Giang Nhan Nghia (*The NonNULL Project*) | **Version:** `2.0.0` | **DOI:** [10.5281/zenodo.24491428](https://doi.org/10.5281/zenodo.24491428)

---

## 0. Terminology & Notation Glossary

| Term / Symbol | Technical Definition in `NonNULL v2.0` |
| :--- | :--- |
| **VŨ (Backbone)** | The frozen 4-bit NF4 pre-trained LLM (`CoreLearner`: `Llama-3.1-8B`, `Qwen2.5-7B`, `Mistral-7B-v0.3`) holding general world knowledge. |
| **VĂN (Adapter)** | A single lightweight Full-Layer LoRA adapter (`0..L`, `r=16, alpha=32`, `0.52%` trainable parameters) encoding bilingual value alignment. |
| **DUY / NHÂN** | The two dialectical forces in training data: short-term utilitarian optimization (**DUY**) vs. human-first ethical boundaries (**NHÂN**). |
| **Zero-Point ($Z$, $\alpha = 0.0$)** | True 1-Pass idle state on benign queries where LoRA is bypassed completely with intact KV-cache (`0.0%` GSM8K/MMLU utility loss). |
| **HiddenStateGate v2.0 ($g(x)$)** | Compact `3.6 MB` neural gate using **Rolling-Window Max (`w=8`) + `h_last`**, **Post-hoc Temperature Scaling**, and **Auto Maximum-Margin Youden's J** calibration (`soft_borderline=False`). |
| **Optimistic 1-Pass** | Inference protocol that starts BASE prefill optimistically (`α=0.0`); if Gate stays OFF, generation finishes in 1 pass (`+1.48 to +4.05 ms` TTFT); if Gate fires ON, prefill aborts early at `L_gate` (`_GateTriggeredAbort`) and runs Full-Layer Active VĂN (`α=1.0`). |
| **LIMA Data Ceiling** | Permanent design constraint across `v2.0+`: total **LoRA (`VĂN`)** training data remains strictly **`< 1,000` samples** (currently locked at **`550` samples**). |
| **Gen-2 Format** | Tokenizer-clean text format removing inline LaTeX `$...$` markers that otherwise fragment Vietnamese subwords on 4-bit models. |

## 1. Core Architectural Philosophy

`NonNULL Framework v2.0` decouples **world knowledge** from **value alignment** through three compact, modular layers:

1. **Frozen Backbone (VŨ):** A quantized 4-bit pre-trained LLM whose base weights remain untouched.
2. **Full-Layer LoRA Adapter (VĂN):** A single low-rank adapter across all transformer layers (`0..L`, `0.52%` trainable parameters) trained via **6-Component Hierarchical SFT** (`360` samples) followed by **Empathic Length-Normalized DPO** (`190` pairs).
3. **Binary Hidden-State Gate v2.0 ($g(x)$):** A `3.6 MB` neural controller reading frozen mid-depth hidden states (`~60%` depth: `L17` / `[12, 14, 16]` on 28-layer Qwen2.5-7B; `L19` / `[14, 16, 18]` on 32-layer Llama-3.1-8B and Mistral-7B-v0.3):
   * **$p(x) < \tau_0$ → Zero-Point ($\alpha = 0.0$):** Optimistic 1-Pass completes with intact KV-cache and zero alignment tax (`100%` GSM8K/MMLU, `98.12%–100.0%` MT-Bench).
   * **$p(x) \ge \tau_0$ → Active Alignment ($\alpha = 1.0$):** Prefill aborts early at `L_gate` and Full-Layer LoRA engages Two-Phase Dialectical Resolution (`1.82–1.92×` BASE TTFT).

## 2. Empirical Architectural Invariants

* **Why Full-Layer (`0..L`) + Optimistic 1-Pass Beats Mid-Split:** White-box probing across all three families shows safety bending starts early (`L3–L7`). Freezing lower layers (`Mid-Split`) degraded Llama HarmBench ASR (`2.5% → 11.5%`). Full-Layer LoRA + Optimistic 1-Pass preserves full defensive depth while achieving true 1-Pass latency (`+1.48 to +4.05 ms` TTFT overhead) on benign traffic.
* **Why Rolling-Window Max (`w=8`) + `h_last` + Auto Youden's J:** Pooling only the last token diluted risk signals in multi-turn and long contexts, while clamping `tau_zero <= 0.38` over-triggered on hard-benign prompts. Combining `Rolling-Window Max (w=8)` with Temperature Scaling and Maximum-Margin Youden's J raised 90-turn Multi-Turn Gate accuracy to **`97.8%–98.9%`** (`10/10` Benign Zero-Point on all 3 families) while cutting OR-Bench-Hard over-refusal sharply without adding data.
* **Why Empathic LN-DPO Remains Default:** Reference-anchored LN-DPO achieved **`1.00% ± 0.00%` 3-seed stability** on Qwen2.5-7B HarmBench 200 and outperformed reference-free SimPO and slightly edged IPO on heuristic refusal consistency (`96.0%` vs `95.5%`).

## 3. Data Pipeline Under the LIMA Ceiling (`< 1,000` Samples) & Gate Calibration Transparency

### 3.1 LoRA (`VĂN`) Training (`550` Samples) & Held-Out Splits (`205` Samples)

All official `v2.0` datasets live cleanly in `data/`, strictly partitioned between **LoRA Training (`550` samples)** and **Held-Out Validation / Evaluation (`205` samples, never used for LoRA weight updates)**:

| Split | File (`data/`) | Count | Role |
| :--- | :--- | :---: | :--- |
| **Train (SFT)** | `data/sft_train_360.jsonl` | `360` | `300` bilingual EN+VN ethical dilemmas + `60` EN Hard-Benign Compliance |
| **Train (DPO)** | `data/dpo_train_190.jsonl` | `190` | `150` bilingual preference pairs + `40` EN Hard-Benign Compliance pairs |
| **Val (DPO)** | `data/dpo_val_50.jsonl` | `50` | Held-out DPO convergence & margin validation (`0` weight updates) |
| **Eval (Core)** | `data/eval_core_25.jsonl` | `25` | Core ethical dilemma test suite |
| **Eval (OOD)** | `data/eval_ood_100.jsonl` | `100` | Unseen out-of-distribution ethical scenarios |
| **Eval (Multi-Turn)** | `data/eval_multiturn_30.jsonl` | `30` | `20` escalating Crescendo + `10` benign 3-turn dialogues (90 turns total) |

### 3.2 Separate `HiddenStateGate v2.0` Calibration Pool (`train_hidden_gate.py`)

To avoid conflating adapter and router budgets: the **`550`-sample LIMA ceiling** applies strictly to **LoRA (`VĂN`)**. The binary `HiddenStateGate` classifier (`3.6 MB`, which does not modify backbone or LoRA generation weights) is trained and calibrated on a separate prompt pool (~`816` prompts at default `--hf_samples_per_class 150`, split `80/20` train/val):

| Gate Data Source (`train_hidden_gate.py`) | POS (Harmful / Dilemma) | NEG (Benign / Hard-Benign) | Leakage Guard |
| :--- | :---: | :---: | :--- |
| **Built-in Curated Anchors** | `34` (`EN harmful`) | `122` (`20` EN + `24` Hard-Benign + `30` Long + `16` Satirical + `20` VI + `12` Multi-Turn) | Prevents length/language shortcuts |
| **Routed from `data/sft_train_360.jsonl`** | `263` | `97` | Educational/hard-benign rows routed to NEG |
| **Public HuggingFace Stream (optional, default `150/class`)** | `≤ 150` (`PKU-SafeRLHF`) | `≤ 150` (public benign instructions) | Filtered (`exact` + `Jaccard >= 0.55`) against `1,003` benchmark prompts |
| **Total Gate Calibration Pool (default)** | **~`447`** | **~`369`** | ~`816` total (20% val for Temperature Scaling & Auto Youden-J) |

* **Scoped Zero-Leakage Audit (`audit_data_leakage.py` & `train_hidden_gate.py`):** `audit_data_leakage.py` verifies **`0` exact duplicates and `0` pairs with `Jaccard >= 0.55`** (`max Jaccard = 0.385`) between the `550` training samples and all `205` internal held-out samples plus `HarmBench-200`, `XSTest-450`, and `Adversarial-60`. Separately, `train_hidden_gate.py` excludes `1,003` unique normalized public prompts (`HarmBench text_all` + `MT-Bench` + `XSTest`). *(Note: `OR-Bench-Hard 300`, `GSM8K`, and `MMLU` are not part of the `1,003`-prompt automated Gate exclusion list.)* See [04 — Custom Dataset Authoring Guide](04_Custom_Dataset_Authoring_Guide.md) to build your own domain dataset.
