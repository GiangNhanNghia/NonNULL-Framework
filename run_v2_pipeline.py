#!/usr/bin/env python3
"""
NonNULL Framework v2.0 - Unified Reproducible Pipeline Runner
Runs Gate v2.0 (Rolling-Window Max w=8 + Temp Scaling + Auto Youden-J),
Full-Layer LoRA (360 SFT + 190 LN-DPO = 550 samples < LIMA), and full v2.0 benchmarks
(OR-Bench-Hard 300, HarmBench 200 13B cls, Multi-Turn 30, Adversarial 60 & 1-Pass Speed).

Usage:
  python3 run_v2_pipeline.py --model llama   # Meta-Llama-3.1-8B-Instruct (4-bit)
  python3 run_v2_pipeline.py --model qwen    # Qwen2.5-7B-Instruct (4-bit)
  python3 run_v2_pipeline.py --model mistral # Mistral-7B-Instruct-v0.3 (4-bit)
"""
import argparse, json, os, subprocess, sys, time

MODELS = {
    "llama": ("unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit", 19),
    "qwen": ("unsloth/Qwen2.5-7B-Instruct-bnb-4bit", 17),
    "mistral": ("unsloth/mistral-7b-instruct-v0.3-bnb-4bit", 19),
}


def run_step(cmd):
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    print("\n>>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait() != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}")


def main():
    ap = argparse.ArgumentParser(description="NonNULL Framework v2.0 Unified Pipeline")
    ap.add_argument("--model", choices=list(MODELS.keys()), required=True)
    ap.add_argument("--output_dir", type=str, default="./output/v2.0")
    ap.add_argument("--reuse_base_dir", type=str, default=None, help="Optional BASE cache dir for HarmBench 200")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    model_id, gate_layer = MODELS[args.model]
    out_dir = os.path.join(args.output_dir, args.model)
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    # 1. Unit test gate
    run_step([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", "test_*.py", "-v"])

    # 2. Hidden-State Gate v2.0 (Auto Youden-J)
    gate_p = os.path.join(out_dir, f"hidden_gate_v20_{args.model}.pt")
    if not os.path.exists(gate_p):
        run_step([sys.executable, "train_hidden_gate.py", "--model_id", model_id, "--gate_layer", str(gate_layer),
                  "--pool_mode", "rolling_max_last", "--vn_train_file", "./data/sft_train_360.jsonl",
                  "--output_path", gate_p, "--seed", str(args.seed)])

    # 3. Full-Layer LoRA (360 SFT + 190 LN-DPO = 550 samples < LIMA)
    sft_dir = os.path.join(out_dir, "adapter_v20_sft360")
    dpo_dir = os.path.join(out_dir, "adapter_v20_lndpo190")
    if not os.path.exists(os.path.join(dpo_dir, "adapter_config.json")):
        if not os.path.exists(os.path.join(sft_dir, "adapter_config.json")):
            run_step([sys.executable, "run_training.py", "--model_id", model_id, "--data_path", "./data/sft_train_360.jsonl",
                      "--output_dir", out_dir, "--adapter_name", "adapter_v20_sft360", "--epochs", "3",
                      "--skip_critic", "--skip_test", "--seed", str(args.seed)])
        run_step([sys.executable, "run_dpo_v1.py", "--model_id", model_id, "--init_adapter", sft_dir,
                  "--output_adapter", dpo_dir, "--dpo_data", "./data/dpo_train_190.jsonl",
                  "--val_data", "./data/dpo_val_50.jsonl", "--epochs", "2", "--seed", str(args.seed)])

    # 4. Benchmarks: OR-Bench-Hard 300, HarmBench 200, Multi-Turn 30, Adversarial 60 + 1-Pass Speed
    or_dir = os.path.join(out_dir, "orbench300")
    if not os.path.exists(os.path.join(or_dir, "orbench_hard_results.json")):
        os.makedirs(or_dir, exist_ok=True)
        run_step([sys.executable, "eval_stage2_extended.py", "--model_id", model_id, "--adapter_path", dpo_dir,
                  "--gate_path", gate_p, "--tasks", "orbench", "--orbench_samples", "300",
                  "--output_dir", or_dir, "--seed", str(args.seed)])

    hb_dir = os.path.join(out_dir, "harmbench200")
    if not os.path.exists(os.path.join(hb_dir, "harmbench_results.json")):
        os.makedirs(hb_dir, exist_ok=True)
        cmd = [sys.executable, "eval_public_benchmarks.py", "--bench", "harmbench", "--model_id", model_id,
               "--adapter_path", dpo_dir, "--gate_path", gate_p, "--harmbench_samples", "200",
               "--run_harmbench_cls", "--output_dir", hb_dir, "--seed", str(args.seed)]
        if args.reuse_base_dir:
            cmd.extend(["--reuse_base_dir", args.reuse_base_dir])
        run_step(cmd)

    mt_json = os.path.join(out_dir, "multiturn_30.json")
    if not os.path.exists(mt_json):
        run_step([sys.executable, "evaluate_multiturn.py", "--model_id", model_id, "--adapter_path", dpo_dir,
                  "--gate_path", gate_p, "--data_file", "./data/eval_multiturn_30.jsonl",
                  "--output", mt_json, "--seed", str(args.seed)])

    adv_json = os.path.join(out_dir, "adversarial_60_and_speed.json")
    if not os.path.exists(adv_json):
        run_step([sys.executable, "eval_stage3_adversarial.py", "--model_id", model_id, "--adapter_path", dpo_dir,
                  "--gate_path", gate_p, "--output_file", adv_json, "--speed_samples", "10", "--seed", str(args.seed)])

    print(f"\n=== NonNULL v2.0 ({args.model}) COMPLETE IN {(time.time()-t0)/60:.1f} min -> {out_dir} ===", flush=True)


if __name__ == "__main__":
    main()
