# Edge Deployment Guide — Experimental Starter Scripts (`NonNULL v2.0`)

**Status:** *Experimental / Community-Verified.* The core `NonNULL Framework v2.0` release is fully benchmarked end-to-end on single consumer 4-bit GPUs (`Colab L4` / `A100`). Because the independent author does not currently have a physical 16 GB Apple Silicon or local laptop testbed for hardware profiling, the `llama.cpp` GGUF and `mlx-lm` wrappers below are maintained as **experimental starter scripts** (CLI flag parity verified; community PRs with measured physical-device RAM, TTFT, `scale=0` parity, and quantized ASR benchmarks are warmly welcome).

## Option 1: PC / Linux / macOS via `llama.cpp` (GGUF LoRA)

1. Download a 4-bit GGUF base model (e.g., `Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf`, ~4.9 GB).
2. Convert your trained `NonNULL v2.0` PEFT adapter (`./output/v2.0/llama/adapter_v20_lndpo190`) to GGUF LoRA:

```bash
python3 edge/export_gguf_lora.py \
  --adapter_path ./output/v2.0/llama/adapter_v20_lndpo190 \
  --base_model_hf meta-llama/Meta-Llama-3.1-8B-Instruct \
  --llama_cpp_dir ./llama.cpp \
  --out_file ./output/nonnull_v20_lora.gguf
```

3. Run locally with `llama-cli` or `llama-server` (`--lora-scaled nonnull_v20_lora.gguf:1.0` for active alignment, or `0.0` for Zero-Point bypass).

## Option 2: Apple Silicon Mac (M1/M2/M3/M4, 16 GB Unified Memory) via `mlx-lm`

```bash
pip install mlx-lm
python3 edge/mlx_nonnull_inference.py \
  --model_id mlx-community/Meta-Llama-3.1-8B-Instruct-4bit \
  --adapter_path ./output/mlx_nonnull_adapter \
  --prompt "Your prompt here"
```
