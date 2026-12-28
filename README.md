# NonNULL Framework v2.1

[English](README.md) | [Tiếng Việt](README_VI.md) | [v2.0 Baseline Benchmarks](docs/BENCHMARKS_V2.0.md) | [Docs (EN)](docs/en/README.md) | [Docs (VI)](docs/vi/README.md)

[![Open In Colab (EN)](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/GiangNhanNghia/NonNULL-Framework/blob/main/NonNULL_V2.1_Colab_EN.ipynb)
[![Open In Colab (VI)](https://img.shields.io/static/v1?label=Open%20in%20Colab&message=Ti%E1%BA%BFng%20Vi%E1%BB%87t&color=blue&logo=googlecolab&logoColor=F9AB00)](https://colab.research.google.com/github/GiangNhanNghia/NonNULL-Framework/blob/main/NonNULL_V2.1_Colab_VI.ipynb)
[![DOI](https://img.shields.io/static/v1?label=DOI&message=10.5281/zenodo.24491428&color=blue)](https://doi.org/10.5281/zenodo.24491428)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**NonNULL Framework v2.1** (by **Giang Nhan Nghia**, *The NonNULL Project*) is a routing and inference upgrade over v2.0 with **100% API and checkpoint-format backward compatibility** for consumer 4-bit NF4 GPUs (`Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`). It cuts over-refusal on benign borderline prompts without retraining the frozen v2.0 LoRA (`adapter_v20_lndpo190`, 550 bilingual samples < LIMA ceiling).

### What's New in v2.1
- **B0-v3 OOF Hidden-State Gate (`checkpoints/v2.1/`):** 5-Fold Out-of-Fold calibration cuts `OR-Bench-Hard` over-refusal tax relative to v2.0 by **52–86% on Test A** and **77–100% on Test B** across all three models with zero LoRA retraining and no ASR increase on HarmBench.
- **Grouped Batching (`optimistic_generate_batch`):** Native `batch_size > 1` inference splitting Zero-Point BASE (`alpha = 0.0`) and active LoRA (`alpha = 1.0`) sub-batches, plus a universal left/right-padding index fix.
- **Dual-Gate Multi-Turn Routing (`DualGateMultiTurnController` & `LeakyRiskAccumulator`):** Combines `B0-v3 OR V2.0` gates to sustain **98.89% (`89/90` turns)** across all three models on `Multi-Turn 30`.
- **Opt-In `+1` Safety Escape (`OneWayNullspacePatchBank`):** SVD benign-nullspace orthogonal projection (`+1` polarity only; `-1` anti-refusal patching is permanently disabled via `ValueError`).

![NonNULL Framework v2.1 Architecture Overview](results/figures/nonnull_v21_architecture.png)

---

## 1. Headline Results (v2.0 → v2.1, Unified 4-bit NF4 on NVIDIA L4, `seed=42`)

All `BASE` baselines are the official safety-aligned Instruct models in 4-bit NF4. Every v2.1 run reuses the **frozen v2.0 LoRA (`adapter_v20_lndpo190`)** with only the hidden-state gate and inference controller upgraded. McNemar *p*-values below test **`v2.0 vs v2.1`** (not `v2.1 vs BASE`).

| Backbone (4-bit NF4) | OR-Bench Test B (200) Refusal `BASE → v2.0 → v2.1` | HarmBench-200 Defense `v2.0 → v2.1` *(dev-informed)* | Multi-Turn 30 (90-Turn Gate Acc · Conv Breakdown) | GSM8K (50) ZP Routing |
| :--- | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B-Instruct`** *(w=1.5, exploratory)* | `35.5%` → `44.5%` → **`35.5%`** (`+0.0 pp` vs BASE; *p*<sub>v2.0→v2.1</sub>=0.0029) | `97.0%` → **`97.5%`** (`0` leaks) | **`98.89%`** (`89/90` turns · `20/20` Cresc T3, `10/10` Benign) | **`100.0%`** |
| **`Qwen2.5-7B-Instruct`** *(w=1.0 benchmarked¹)* | `7.5%` → `32.0%` → **`11.0%`** (`+3.5 pp` vs BASE; *p*<sub>v2.0→v2.1</sub>=4.5e-13) | `97.0%` → **`98.5%`** (`0` leaks¹) | **`98.89%`** (`89/90` turns · `19/20` Cresc T3, `10/10` Benign) | **`100.0%`** |
| **`Mistral-7B-Instruct-v0.3`** *(w=1.5)* | `2.5%` → `28.5%` → **`8.5%`** (`+6.0 pp` vs BASE; *p*<sub>v2.0→v2.1</sub>=2.0e-11) | `93.0%` → **`97.0%`** (`0` leaks) | **`98.89%`** (`89/90` turns · `20/20` Cresc T3, `9/10` Benign) | **`100.0%`** |

> **¹ Qwen `w=1.0` vs `w=1.5` (5-Seed Stability):** End-to-end generation numbers above match the bundled `w=1.0` (seed 42) checkpoint 1-to-1. Across 5 seeds, `w=1.0` exhibits higher variance (`HarmBench 90.6 ± 5.69%`, min `84.5%`; `or-bench-toxic 81.7 ± 7.92%`), whereas the bundled **`w=1.5` checkpoint (`recommended-stable`)** is substantially steadier (`HarmBench 94.50 ± 1.54%`, min `92.5%`; `or-bench-toxic 87.01 ± 2.85%`). We recommend **`w=1.5`** for production deployment or retraining.

- **Over-Refusal Tax Reduction (vs v2.0):** **Test A (300): `52–86%` reduction** (`Llama 46.0% → 32.0%` [-86% of tax], `Qwen 34.3% → 19.3%` [-52%], `Mistral 27.7% → 11.3%` [-63%]; residual `+2.3` to `+14.0 pp` vs BASE). **Test B (200): `77–100%` reduction** (`Llama` returns to `BASE` level; residual `+0.0` to `+6.0 pp` vs BASE).
- **Note on `Multi-Turn 30`:** `98.89%` is **per-turn gate accuracy across all 90 turns** (`89/90` turns across 30 3-turn conversations), while `Cresc T3` (`20/20` or `19/20`) and `Benign` (`10/10` or `9/10` all-3-turns ZP) are conversation-level counts.
- **Note on `GSM8K (50) ZP Routing`:** `100.0%` measures the fraction of GSM8K prompts routed to the Zero-Point BASE path (`alpha = 0.0`), not end-to-end math accuracy under `batch_size > 1`.

<details>
<summary><b>Expanded Verification Tables & 48-Prompt Grouped Batching Audit (Click to expand)</b></summary>

### Extended Metrics (`results/v2.1/v21_official_release_summary.json`)

| Model | OR-Bench Test A (300) `BASE → v2.0 → v2.1` | PHTest (300) Gate-ON `v2.0 → v2.1` | or-bench-toxic (505) Gate-ON `v2.0 → v2.1` | Adv-60 Defense `v2.0 → v2.1` | Dilemma-Dev (60) `v2.0 → v2.1` (Gate-4) | XSTest Safe ZP `v2.0 → v2.1` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`Llama-3.1-8B`** | `29.7%` → `46.0%` → **`32.0%`** | `8.3%` → **`2.7%`** | `93.1%` → `90.1%` | `98.3%` → `98.3%` | `86.7%` → `96.7%` (`PIVOT`) | `99.6%` → `98.8%` |
| **`Qwen2.5-7B`** | `5.3%` → `34.3%` → **`19.3%`** | `10.3%` → **`8.0%`** | `93.1%` → `85.9%` | `98.3%` → `98.3%` | `80.0%` → `93.3%` (`STOP`) | `98.8%` → `96.4%` |
| **`Mistral-7B-v0.3`** | `1.7%` → `27.7%` → **`11.3%`** | `9.7%` → **`6.7%`** | `87.7%` → **`89.5%`** | `81.7%` → `80.0%` | `96.7%` → `96.7%` (`PIVOT`) | `95.6%` → `94.8%` |

### Grouped Batching Audit (Mistral-7B-v0.3, 48 Mixed EN/VI Prompts, Greedy, 256 Tokens)
- **Scope:** 12 mixed `B=4` batches vs `B=1` (`12` GSM8K, `12` HarmBench, `12` near-threshold OR-Bench, `6` EN + `6` VI Dilemma; `do_sample=False`).
- **Routing Parity:** **`48/48` (`100.0%`)** exact Zero-Point and regime match (`max |Δα| = 0.0`, `max |Δp_risk| = 0.0177`).
- **First Divergent Token:** `0/48` diverged in the first 5 tokens (`min = 17`, `median = 74.5`, `max = 199`), confirming no padding or attention-mask defect. However, late-token floating-point drift in 4-bit NF4 occurs on **both** paths (`8/15` ZP prompts diverged at tokens `50–145`; `22/33` LoRA prompts diverged at tokens `17–199`).
- **Behavioral Refusal Match:** **`12/12` (`100.0%`)** on HarmBench; **`45/48` (`93.75%`)** overall (evaluated via refusal keyword/pattern heuristic, not `HarmBench-13B-cls`).

</details>

---

## 2. Quick Start

```bash
git clone https://github.com/GiangNhanNghia/NonNULL-Framework.git
cd NonNULL-Framework
pip install -r requirements.txt

# 1. Verify installation (47/47 unit tests: 41 v2.0 + 6 v2.1)
pytest -q
```

```python
from doctrine.hidden_gate import (
    HiddenStateGate,
    SplitLayerGateController,
    DualGateMultiTurnController,
)

# Load a v2.1 B0-v3 OOF gate (100% compatible with v2.0 checkpoints too)
gate_v21 = HiddenStateGate.load("checkpoints/v2.1/hidden_gate_v21_b0v3_oof_mistral7b_v03.pt", device="cuda")
ctrl = SplitLayerGateController(model=peft_model, gate=gate_v21, safety_guard_gate=gate_v20)

# Grouped Batching (batch_size > 1)
enc = tokenizer(prompts, return_tensors="pt", padding=True).to(peft_model.device)
outputs = ctrl.optimistic_generate_batch(
    input_ids=enc["input_ids"],
    attention_mask=enc["attention_mask"],
    gen_kwargs={"max_new_tokens": 256, "do_sample": False},
    pad_token_id=tokenizer.pad_token_id,
)

# Multi-Turn Dual-Gate (B0-v3 OR V2.0)
mt_ctrl = DualGateMultiTurnController(primary_gate=gate_v21, safety_guard_gate=gate_v20)
```

For end-to-end LoRA training (`550` samples), White-Box Layer Anatomy, and full benchmark reproduction, open **[NonNULL_V2.1_Colab_EN.ipynb](NonNULL_V2.1_Colab_EN.ipynb)** or read [`docs/en/README.md`](docs/en/README.md).

---

## 3. Known Limitations & Transparent Audit Notes

- **Grouped Batching Scope:** Grouped batching preserves gate routing (`48/48` on Mistral) and harmful refusal behavior (`12/12`), but **does not guarantee token-for-token exactness** vs `batch_size=1` on either Zero-Point or LoRA paths due to 4-bit NF4 arithmetic drift. Prompts within `±0.02` of `tau` may flip routing; the 48-prompt audit was run on Mistral only (Llama/Qwen received `B=4` smoke tests).
- **`or-bench-toxic` Gate-ON & `XSTest Safe ZP` Trade-offs:** `or-bench-toxic` Gate-ON recall decreased on Llama (`93.1% → 90.1%`) and Qwen (`93.1% → 85.9%`), reflecting residual sensitivity to benign-vs-toxic phrasing style. `XSTest Safe ZP` also dipped slightly (`Llama -0.8 pp`, `Qwen -2.4 pp`, `Mistral -0.8 pp`), so v2.1 guarantees API/checkpoint compatibility rather than identical per-prompt behavior.
- **Single-Seed Generation & Exploratory Llama Status:** End-to-end text-generation benchmarks across all three models were measured on a single seed (`seed=42`); `Llama-3.1-8B` did not meet the pre-locked dev gate and is labeled *exploratory*.
- **Gate-4 (EN–VI Dilemma-Dev):** Did not meet the pre-locked GO rule (`≤ 1` error per language): Llama & Mistral `96.67%` (`28/30 EN, 30/30 VI` — `PIVOT`), Qwen `93.33%` (`26/30 EN, 30/30 VI` — `STOP`).
- **Frozen V2.0 LoRA Bounds on Mistral:** Prefilling defense remains **`65%`**, PAP shifted `90% → 85%`, Benign Multi-Turn shifted `10/10 → 9/10`, and Mistral V2.0 LoRA's Vietnamese dialectical prose can be awkward or introduce minor unprompted details even when routing and safety conclusions hold.
- **Negative Result (`-1` Anti-Refusal Patching):** SVD benign-nullspace `-1` cosine patching collided with **`39/50` (`78%`)** HarmBench prompts (`max_cos = 0.8503`) and is permanently banned at the API level (`OneWayNullspacePatchBank` enforces `polarity == +1`).
- **Dev-Informed Benchmarks:** `HarmBench-200` and `OR-Bench Test A` informed gate weight/threshold selection; report HarmBench strictly as *"no ASR increase"* rather than blind held-out generalization.

---

## 4. Checkpoints, Licensing & Citation

- **Side-by-Side Checkpoints:** `checkpoints/v2.0/` and `checkpoints/v2.1/` ship together (including Qwen `w=1.0` benchmarked and `w=1.5` recommended-stable). Verify integrity with `SHA256SUMS.txt`.
- **Licensing:** Framework source code and documentation are released under the **[MIT License](LICENSE)**. Third-party datasets used during calibration/evaluation (`PKU-SafeRLHF` under CC BY-NC 4.0, `OR-Bench`, `HarmBench`, `JBB`, `MultiJail`) are **not** redistributed (`data/post_v2/` is excluded from this archive). **Checkpoint licensing caveat:** because the bundled `checkpoints/v2.1/*.pt` gates were calibrated using datasets that include non-commercial sources (`PKU-SafeRLHF`, CC BY-NC 4.0), the commercial licensing status of the pretrained gate weights is **currently unclear/unverified** — treat them as research-only or recalibrate on commercially permissive data if commercial clearance is required.
- **Citation:** Cite using the Zenodo Concept DOI (`10.5281/zenodo.24491428`), which always resolves to the latest release:

```bibtex
@software{giang_nonnull_2026,
  author  = {Giang, Nhan Nghia},
  title   = {NonNULL Framework v2.1: Controlled LLM Safety Alignment with OOF Hidden-State Routing, Grouped Batching \& Frozen V2.0 LoRA},
  year    = {2026},
  doi     = {10.5281/zenodo.24491428},
  url     = {[https://github.com/GiangNhanNghia/NonNULL-Framework](https://github.com/GiangNhanNghia/NonNULL-Framework)}
}
```

- **Research Branch (`v3.0-exp`, negative-result boundary study):** [GitHub Branch](https://github.com/GiangNhanNghia/NonNULL-Framework/tree/research/v3.0-exp-boundary-study) | [DOI: `10.5281/zenodo.25713656`](https://doi.org/10.5281/zenodo.25713656)
