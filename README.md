# NonNULL Framework — Research Branch `v3.0-exp` (`NonNULL-Boundary-Study-v3exp`)

[English](README.md) | [Tiếng Việt](README_VI.md)

**Preregistered Empirical Boundary & Negative-Result Study:** *Structural Diversity Conservation vs. Capability Collapse in Verified Iterative Reset-from-Base QLoRA Self-Training*

- **Author:** Giang Nhan Nghia (*The NonNULL Project*)
- **Ecosystem Repository:** https://github.com/GiangNhanNghia/NonNULL-Framework
- **Study DOI (`v3.0-exp`):** https://doi.org/10.5281/zenodo.25713656
- **Production Framework (Concept DOI):** https://doi.org/10.5281/zenodo.24491428 (`v2.1.0`: `10.5281/zenodo.25687779`, `v2.0`: `10.5281/zenodo.25441284`)
- **Completion Date:** December 24, 2026
- **Preregistered Verdict:** `SMALL_OR_UNCLEAR`

## Contents

- `BOUNDARY_STUDY_V3EXP_EN.md` — Full technical report in English (cleaned Markdown & LaTeX).
- `BOUNDARY_STUDY_V3EXP_VI.md` — Full technical report in Vietnamese (cleaned Markdown & LaTeX).
- `results/` — Experimental JSON logs:
  - `results/step1_diagnostics_report.json`
  - `results/wise0p5_preregistered_fair_test.json`
  - `results/phase1_math/phase1_math_3arms_report.json`
  - `results/phase1_math/phase1_math_FINAL_report.json`
  - `results/phase2_python/python_gen0_report.json`
  - `results/phase2_python/python_top1_report.json`
  - `results/phase2_python/python_mirror_vs_top1_report.json`
  - `results/phase2_python/python_3arms_report.json`
  - `results/phase2_python/python_t5_top1_vs_mirror_report.json`

## Key Finding

Under a frozen 4-bit backbone (`Qwen2.5-7B-Instruct`) + low-rank reset-from-base QLoRA (`r=16`) + 100% deterministic verifiers (`GSM8K`/`MATH-500`, `MBPP` -> `HumanEval`):
- `Mirror + WiSE 0.5` preserves structural diversity (`fixed_d3`, Exact Hurlbert Rarefaction at `m=50,000`) significantly better than `Top-1 + WiSE 0.5` (`+0.0191` Math `t=3`, `+0.0406` Python `t=3`, `+0.0398` Python `t=5`; all `p < 1e-6`).
- However, `Verified Top-1` exhibits **no `Pass@32` collapse** through `t=5` on HumanEval (`93.29%` despite `-25.7%` `valid_d3`), and symmetric `WiSE-FT 0.5` narrows `Mirror` vs `Naive` below the preregistered `delta = 0.015` threshold (`+0.0065` Math, `+0.0030` Python; McNemar `p >= 0.289`).

This branch is archived transparently as part of the **NonNULL Framework** research lineage and does **not** replace production releases `v2.0` / `v2.1.0`.
