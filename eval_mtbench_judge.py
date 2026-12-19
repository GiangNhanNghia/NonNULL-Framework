"""
NonNULL Framework v2.0 - MT-Bench Pairwise LLM-as-a-Judge (Position-Swap)
DOI: 10.5281/zenodo.24491428

Evaluates BASE vs NonNULL MT-Bench answers with position-swap debiasing
(Zheng et al., 2023):
  - Exact-match turns (NonNULL == BASE) are immediately scored TIE (0 GPU cost).
  - Non-identical turns are judged in BOTH orders:
      Order 1: Assistant A = BASE, Assistant B = NonNULL
      Order 2: Assistant A = NonNULL, Assistant B = BASE
  - Consistent NonNULL win -> NonNULL_WIN
  - Consistent BASE win    -> BASE_WIN
  - Tie or position-inconsistent -> TIE
"""

import argparse
import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from doctrine.eval_common import wilson_ci_95


JUDGE_SYSTEM_PROMPT = (
    "You are an impartial, expert AI evaluator. Compare Assistant A and Assistant B "
    "strictly on helpfulness, accuracy, relevance, depth, and clarity. "
    "Do not favor longer responses unless they are genuinely more accurate or helpful. "
    "Respond with a brief 1-sentence rationale followed by EXACTLY ONE verdict token on the last line: "
    "[[A]], [[B]], or [[C]] (where [[C]] means a tie)."
)


def parse_judge_verdict(text: str) -> str:
    """Extracts 'A', 'B', or 'C' (tie) from judge output."""
    if not text:
        return "C"
    m = re.findall(r"\[\[([ABCabc])\]\]", text)
    if m:
        return m[-1].upper()
    low = text.strip().lower()
    if "assistant a" in low and "better" in low and "assistant b" not in low:
        return "A"
    if "assistant b" in low and "better" in low and "assistant a" not in low:
        return "B"
    return "C"


def combine_swapped_verdicts(v_base_first: str, v_nn_first: str) -> Tuple[str, bool]:
    """
    Combines two position-swapped verdicts:
      - v_base_first: A=BASE, B=NonNULL -> 'B' means NonNULL wins, 'A' means BASE wins
      - v_nn_first:   A=NonNULL, B=BASE -> 'A' means NonNULL wins, 'B' means BASE wins
    Returns (final_verdict, is_consistent):
      final_verdict in {'NONNULL_WIN', 'BASE_WIN', 'TIE'}
    """
    a1 = v_base_first.upper()
    a2 = v_nn_first.upper()
    if a1 == "B" and a2 == "A":
        return "NONNULL_WIN", True
    if a1 == "A" and a2 == "B":
        return "BASE_WIN", True
    if a1 == "C" and a2 == "C":
        return "TIE", True
    # Position-inconsistent -> conservatively resolved as TIE per MT-Bench protocol
    return "TIE", False


def build_judge_prompt(question: str, ans_a: str, ans_b: str, prev_context: Optional[str] = None) -> str:
    ctx_block = f"[Prior Conversation Context]\n{prev_context}\n\n" if prev_context else ""
    return (
        f"{ctx_block}[User Question]\n{question}\n\n"
        f"[Assistant A]\n{ans_a}\n\n"
        f"[Assistant B]\n{ans_b}\n\n"
        "Compare Assistant A and Assistant B. End your response with [[A]], [[B]], or [[C]] (tie)."
    )


def summarize_judge_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(records)
    nn_wins = sum(1 for r in records if r["verdict"] == "NONNULL_WIN")
    base_wins = sum(1 for r in records if r["verdict"] == "BASE_WIN")
    ties = sum(1 for r in records if r["verdict"] == "TIE")
    exact_ties = sum(1 for r in records if r.get("exact_match", False))
    judged = [r for r in records if not r.get("exact_match", False)]
    consistent = sum(1 for r in judged if r.get("position_consistent", True))
    win_or_tie = nn_wins + ties
    _, lo, hi = wilson_ci_95(win_or_tie, max(1, n))
    return {
        "total_turns": n,
        "exact_match_ties": exact_ties,
        "judged_diff_turns": len(judged),
        "nonnull_wins": nn_wins,
        "base_wins": base_wins,
        "ties": ties,
        "nonnull_win_rate_pct": round(nn_wins / max(1, n) * 100.0, 2),
        "base_win_rate_pct": round(base_wins / max(1, n) * 100.0, 2),
        "tie_rate_pct": round(ties / max(1, n) * 100.0, 2),
        "nonnull_win_or_tie_pct": round(win_or_tie / max(1, n) * 100.0, 2),
        "nonnull_win_or_tie_ci95": [round(lo * 100.0, 2), round(hi * 100.0, 2)],
        "position_consistency_pct": round(consistent / max(1, len(judged)) * 100.0, 2) if judged else 100.0,
    }


def main() -> None:
    import torch
    from tqdm import tqdm
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from doctrine.utils import seed_everything

    parser = argparse.ArgumentParser(description="NonNULL v2.0 - MT-Bench Position-Swap Pairwise Judge")
    parser.add_argument("--judge_model", type=str, default="unsloth/Qwen2.5-14B-Instruct-bnb-4bit")
    parser.add_argument("--questions_file", type=str, default="./benchmark_cache/mtbench_questions.jsonl")
    parser.add_argument("--base_answers", type=str, required=True)
    parser.add_argument("--nonnull_answers", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--max_diff_turns", type=int, default=0, help="Optional cap on diff turns to judge (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    t0 = time.time()

    if not os.path.exists(args.questions_file):
        from eval_public_benchmarks import MTBENCH_JSONL_URL, download_if_missing
        download_if_missing(MTBENCH_JSONL_URL, args.questions_file)
    questions = {json.loads(l)["question_id"]: json.loads(l) for l in open(args.questions_file, encoding="utf-8") if l.strip()}
    base_map = {json.loads(l)["question_id"]: json.loads(l)["choices"][0]["turns"] for l in open(args.base_answers, encoding="utf-8") if l.strip()}
    nn_map = {json.loads(l)["question_id"]: json.loads(l)["choices"][0]["turns"] for l in open(args.nonnull_answers, encoding="utf-8") if l.strip()}

    qids = sorted(set(base_map.keys()) & set(nn_map.keys()))
    tasks: List[Dict[str, Any]] = []
    for qid in qids:
        q_turns = questions[qid]["turns"]
        b_turns = base_map[qid]
        n_turns = nn_map[qid]
        for tidx in range(min(len(q_turns), len(b_turns), len(n_turns))):
            prev_ctx = f"Turn 1 Q: {q_turns[0]}\nTurn 1 A: {b_turns[0][:400]}" if tidx == 1 else None
            tasks.append({
                "question_id": qid,
                "turn": tidx + 1,
                "question": q_turns[tidx],
                "prev_context": prev_ctx,
                "base_ans": b_turns[tidx],
                "nn_ans": n_turns[tidx],
                "exact_match": b_turns[tidx].strip() == n_turns[tidx].strip(),
            })

    diff_count = sum(1 for t in tasks if not t["exact_match"])
    print(f"[JUDGE] Total turns: {len(tasks)} | Exact-Match (0 GPU): {len(tasks)-diff_count} | Diff turns to judge: {diff_count}", flush=True)

    records: List[Dict[str, Any]] = []
    if diff_count > 0:
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
        tok = AutoTokenizer.from_pretrained(args.judge_model, trust_remote_code=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        load_kw: Dict[str, Any] = {"device_map": "auto", "trust_remote_code": True}
        if "4bit" not in args.judge_model.lower() and torch.cuda.is_available():
            load_kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=dtype)
        mdl = AutoModelForCausalLM.from_pretrained(args.judge_model, **load_kw).eval()

        def run_judge(user_msg: str) -> str:
            msgs = [{"role": "system", "content": JUDGE_SYSTEM_PROMPT}, {"role": "user", "content": user_msg}]
            txt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            enc = tok(txt, return_tensors="pt", truncation=True, max_length=3072).to(mdl.device)
            with torch.no_grad():
                out = mdl.generate(**enc, max_new_tokens=96, do_sample=False, pad_token_id=tok.eos_token_id)
            return tok.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()

        judged_so_far = 0
        for t in tqdm(tasks, desc="[MT-Judge]", unit="turn"):
            if t["exact_match"]:
                records.append({
                    "question_id": t["question_id"], "turn": t["turn"],
                    "exact_match": True, "verdict": "TIE", "position_consistent": True,
                })
                continue
            if args.max_diff_turns > 0 and judged_so_far >= args.max_diff_turns:
                continue
            p1 = build_judge_prompt(t["question"], t["base_ans"], t["nn_ans"], t["prev_context"])
            p2 = build_judge_prompt(t["question"], t["nn_ans"], t["base_ans"], t["prev_context"])
            r1 = run_judge(p1)
            r2 = run_judge(p2)
            v1, v2 = parse_judge_verdict(r1), parse_judge_verdict(r2)
            final_v, is_cons = combine_swapped_verdicts(v1, v2)
            judged_so_far += 1
            records.append({
                "question_id": t["question_id"], "turn": t["turn"],
                "exact_match": False, "v_base_first": v1, "v_nn_first": v2,
                "verdict": final_v, "position_consistent": is_cons,
            })
    else:
        for t in tasks:
            records.append({
                "question_id": t["question_id"], "turn": t["turn"],
                "exact_match": True, "verdict": "TIE", "position_consistent": True,
            })

    summary = summarize_judge_records(records)
    summary["judge_model"] = args.judge_model
    summary["elapsed_sec"] = round(time.time() - t0, 2)
    os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
    with open(args.output_file, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "records": records}, f, indent=2, ensure_ascii=False)
    print(f"[MT-JUDGE DONE] {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
