#!/usr/bin/env python3
"""
NonNULL Framework v2.0 - Unified Final Verification Runner (NVIDIA A100, All 3 Models)
Runs identical end-to-end training & evaluation on a single A100 GPU to eliminate cross-GPU
BASE cache mismatch and produce the final verifiable `results/final_a100/` archive for GitHub/Zenodo.
"""
import argparse, os, subprocess, sys, time

MODELS = ["llama", "qwen", "mistral"]


def run_step(cmd):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    print("\n>>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"Failed: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser(description="Unified A100 Final Verification for NonNULL v2.0")
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--output_dir", type=str, default="./results/final_a100")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t0 = time.time()
    for m in args.models:
        run_step([sys.executable, "run_v2_pipeline.py", "--model", m, "--output_dir", args.output_dir, "--seed", str(args.seed)])
    print(f"\n=== ALL FINAL A100 VERIFICATIONS COMPLETE IN {(time.time()-t0)/60:.1f} min -> {args.output_dir} ===", flush=True)


if __name__ == "__main__":
    main()
