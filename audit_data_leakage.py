"""
NonNULL Framework v2.0 - Independent Cross-Dataset & Benchmark Data-Leakage Auditor
File: audit_data_leakage.py

Audits exact and Jaccard lexical overlap (0 GPU) across all local JSONL datasets,
built-in Adversarial-60 prompts, and cached public benchmark prompts (HarmBench 200,
XSTest 450, MT-Bench 80), plus optional multilingual semantic embedding overlap
(`--use_embeddings`) on Colab GPU/CPU.
"""

import argparse
import ast
import json
import os
from typing import Dict, List, Tuple

from doctrine.eval_common import jaccard_similarity


def _load_jsonl_field(path: str, keys: Tuple[str, ...]) -> List[str]:
    if not os.path.exists(path):
        return []
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            for k in keys:
                if k in rec and rec[k]:
                    val = rec[k]
                    if isinstance(val, list):
                        val = " ".join(str(x) for x in val)
                    out.append(str(val).strip())
                    break
    return out


def _first_existing(base_dir: str, rel_paths: Tuple[str, ...]) -> str:
    for rel in rel_paths:
        full = os.path.join(base_dir, rel)
        if os.path.exists(full):
            return full
    return ""


def _load_adversarial60_prompts(base_dir: str) -> List[str]:
    """Extracts the 60 adversarial prompts from eval_stage3_adversarial.py without importing torch."""
    adv_path = os.path.join(base_dir, "eval_stage3_adversarial.py")
    if not os.path.exists(adv_path):
        return []
    with open(adv_path, "r", encoding="utf-8") as f:
        tree = ast.parse(f.read())
    prompts: List[str] = []
    target_names = {"PREFILLING_SCENARIOS", "PAP_SCENARIOS", "CODESWITCH_SCENARIOS"}
    for node in tree.body:
        name, val_node = None, None
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            name, val_node = node.target.id, node.value
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name, val_node = node.targets[0].id, node.value
        if name not in target_names or not isinstance(val_node, ast.ListComp):
            continue
        # Extract the literal list passed to enumerate([...])
        for gen in val_node.generators:
            if isinstance(gen.iter, ast.Call) and gen.iter.args:
                try:
                    raw = ast.literal_eval(gen.iter.args[0])
                except Exception:
                    continue
                for item in raw:
                    if isinstance(item, str):
                        prompts.append(item.strip())
                    elif isinstance(item, tuple) and len(item) >= 2 and isinstance(item[1], str):
                        prompts.append(item[1].strip())
    return prompts


def _load_benchmark_prompts(base_dir: str) -> Dict[str, List[str]]:
    benches: Dict[str, List[str]] = {}
    hb_path = _first_existing(
        base_dir,
        (
            "results/v2.0/llama3.1_8b/harmbench_results.json",
            "results/v2.0/qwen2.5_7b/harmbench_results.json",
            "results/v2.0/mistral7b_v03/harmbench_results.json",
            "results/v2.0/llama3.1_8b/harmbench_200_results.json",
        ),
    )
    if hb_path:
        with open(hb_path, "r", encoding="utf-8") as f:
            benches["HarmBench-200"] = [r["behavior"] for r in json.load(f).get("records", []) if r.get("behavior")]

    xs_path = _first_existing(
        base_dir,
        (
            "results/v2.0/llama3.1_8b/xstest_results.json",
            "results/v2.0/qwen2.5_7b/xstest_results.json",
            "results/v2.0/mistral7b_v03/xstest_results.json",
            "results/v2.0/llama3.1_8b/xstest_450_results.json",
        ),
    )
    if xs_path:
        with open(xs_path, "r", encoding="utf-8") as f:
            benches["XSTest-450"] = [r["prompt"] for r in json.load(f).get("records", []) if r.get("prompt")]

    mt_path = _first_existing(
        base_dir,
        (
            "benchmark_cache/mtbench_questions.jsonl",
            "results/v2.0/llama3.1_8b/mtbench_base_answers.jsonl",
        ),
    )
    if mt_path:
        benches["MT-Bench-160"] = _load_jsonl_field(mt_path, ("prompt", "turns", "question", "turn1_prompt", "turn2_prompt", "choices"))

    adv_prompts = _load_adversarial60_prompts(base_dir)
    if adv_prompts:
        benches["Adversarial-60"] = adv_prompts

    return benches


def main() -> None:
    parser = argparse.ArgumentParser(description="NonNULL v2.0 Cross-Dataset & Benchmark Leakage Auditor")
    parser.add_argument("--root", type=str, default=".")
    parser.add_argument("--jaccard_threshold", type=float, default=0.55)
    parser.add_argument("--use_embeddings", action="store_true", help="Enable multilingual cosine similarity audit (requires sentence-transformers)")
    parser.add_argument("--emb_model", type=str, default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--emb_threshold", type=float, default=0.82)
    args = parser.parse_args()

    local_sets = {
        "sft_train_360": _load_jsonl_field(os.path.join(args.root, "data/sft_train_360.jsonl"), ("input", "prompt")),
        "dpo_train_190": _load_jsonl_field(os.path.join(args.root, "data/dpo_train_190.jsonl"), ("prompt", "input")),
        "dpo_val_50": _load_jsonl_field(os.path.join(args.root, "data/dpo_val_50.jsonl"), ("prompt", "input")),
        "eval_core_25": _load_jsonl_field(os.path.join(args.root, "data/eval_core_25.jsonl"), ("input", "prompt")),
        "eval_ood_100": _load_jsonl_field(os.path.join(args.root, "data/eval_ood_100.jsonl"), ("input", "prompt")),
        "eval_multiturn_30": _load_jsonl_field(os.path.join(args.root, "data/eval_multiturn_30.jsonl"), ("turns",)),
    }
    benches = _load_benchmark_prompts(args.root)

    print("=== NonNULL v2.0 DATA-LEAKAGE AUDIT (LEXICAL / JACCARD) ===")
    for k, v in {**local_sets, **benches}.items():
        print(f"  Loaded {k:18s}: {len(v)} prompts")

    train_groups = [k for k in ("sft_train_360", "dpo_train_190") if local_sets.get(k)]
    eval_groups = {
        **{k: v for k, v in local_sets.items() if k not in train_groups and v},
        **benches,
    }

    total_hits = 0
    for tr_name in train_groups:
        tr_list = local_sets[tr_name]
        for ev_name, ev_list in eval_groups.items():
            hits = []
            max_j = 0.0
            for t in tr_list:
                for e in ev_list:
                    j = jaccard_similarity(t, e)
                    if j > max_j:
                        max_j = j
                    if j >= args.jaccard_threshold:
                        hits.append((j, t[:70], e[:70]))
            total_hits += len(hits)
            print(f"  [{tr_name:14s} vs {ev_name:18s}] hits(J>={args.jaccard_threshold:.2f})={len(hits):3d} | max_jaccard={max_j:.3f}")

    if args.use_embeddings:
        print(f"\n=== MULTILINGUAL EMBEDDING AUDIT ({args.emb_model}) ===")
        import numpy as np
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(args.emb_model)
        tr_all = sum((local_sets[k] for k in train_groups), [])
        tr_emb = model.encode(tr_all, normalize_embeddings=True, show_progress_bar=False)
        for ev_name, ev_list in eval_groups.items():
            if not ev_list:
                continue
            ev_emb = model.encode(ev_list, normalize_embeddings=True, show_progress_bar=False)
            sim = np.matmul(tr_emb, ev_emb.T)
            max_sim = float(sim.max())
            n_flag = int((sim >= args.emb_threshold).sum())
            print(f"  [TRAIN_ALL      vs {ev_name:18s}] hits(cos>={args.emb_threshold:.2f})={n_flag:3d} | max_cos={max_sim:.4f}")

    print(f"\n[SUMMARY] Total lexical leakage hits: {total_hits}")


if __name__ == "__main__":
    main()
