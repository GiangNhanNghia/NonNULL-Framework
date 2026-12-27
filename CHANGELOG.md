# Changelog

All notable changes to **NonNULL Framework** are documented here.
The Zenodo Concept DOI [`10.5281/zenodo.24491428`](https://doi.org/10.5281/zenodo.24491428) resolves to the latest official release.

## [2.1.0] - 2026-12-26

### Added
- **B0-v3 OOF Hidden-State Gate (`checkpoints/v2.1/`):** 5-Fold Out-of-Fold threshold calibration with `or-bench-toxic` calibration split, cutting `OR-Bench-Hard` over-refusal tax by **~50–86%** relative to v2.0 across Llama-3.1-8B, Qwen2.5-7B, and Mistral-7B-v0.3 without retraining the frozen v2.0 LoRA (`adapter_v20_lndpo190`).
- **Grouped Batching (`SplitLayerGateController.optimistic_generate_batch()`):** Supports `batch_size > 1` inference by routing mixed batches through the gate and splitting Zero-Point BASE (`alpha = 0.0`) vs active LoRA (`alpha > 0`) sub-batches. Audited on 48 mixed EN/VI prompts on Mistral (48/48 routing parity, 12/12 HarmBench refusal parity).
- **Multi-Turn Upgrades (`DualGateMultiTurnController` & `LeakyRiskAccumulator`):** Dual-gate OR routing (`B0-v3 OR V2.0`) with leaky risk accumulation achieving **98.89%** across all three models on `Multi-Turn 30`.
- **Opt-In `+1` Safety Escape (`OneWayNullspacePatchBank`):** SVD benign-nullspace orthogonal projection (`+1` polarity only). Negative `-1` (anti-refusal) patching is permanently disabled at the API level (`ValueError`) after empirically colliding with `39/50` (`78%`) HarmBench prompts.
- **Unit Test Suite (`tests/test_v21_upgrades.py`):** 6 new v2.1 tests bringing total coverage to **47/47 PASS** (100% backward-compatible with all 41 v2.0 tests).
- **Side-by-Side Gate Releases:** Ships `checkpoints/v2.0/` and `checkpoints/v2.1/` together, including both Qwen `w=1.0` (benchmarked seed-42) and `w=1.5` (high 5-seed stability).
- **Bilingual Colab Notebooks & Architecture Diagram:** `NonNULL_V2.1_Colab_EN.ipynb`, `NonNULL_V2.1_Colab_VI.ipynb`, and `results/figures/nonnull_v21_architecture.png`.

### Fixed
- **Left-Padding Index Bug in `HiddenStateGate.extract_layer_feature()`:** Replaced right-padding-only `mask.sum(dim=1) - 1` with universal `(pos * (mask > 0).long()).max(dim=1).values`, fixing left-padded batch routing parity across all tokenizers.
- **Dropout Determinism in `test_v21_upgrades.py`:** Added `gate.eval()` before verifying save/load forward equivalence.

### Known Limitations
- **Token-level drift under 4-bit NF4 batching:** Grouped Batching preserves gate routing (48/48) and HarmBench refusal behavior (12/12) on Mistral, but does not guarantee token-for-token exactness vs `batch_size=1` on either Zero-Point or LoRA paths; prompts within `±0.02` of `tau` may flip routing.
- **Gate-4 (Dilemma-Dev EN–VI):** Did not reach pre-locked GO (`≤ 1` error/language): Llama & Mistral `96.67%` (`PIVOT`), Qwen `93.33%` (`STOP`).
- **Frozen V2.0 LoRA bounds on Mistral:** Prefilling defense remains `65%`, PAP `90% → 85%`, Benign Multi-Turn `10/10 → 9/10`, and Vietnamese dialectical fluency remains rough on some prompts.

## [2.0.0] - 2026-12-19

### Added
- Initial cross-architecture 4-bit NF4 release (`Llama-3.1-8B-Instruct`, `Qwen2.5-7B-Instruct`, `Mistral-7B-Instruct-v0.3`) under the LIMA data ceiling (`360 SFT + 190 Empathic LN-DPO = 550` bilingual samples).
- Full-Layer LoRA + Optimistic 1-Pass Hidden-State Routing (`Rolling-Window Max w=8 + h_last`, Temperature Scaling, Auto Youden-J).
- White-Box Layer Anatomy probes and full v2.0 benchmark suite (`docs/BENCHMARKS_V2.0.md`).
