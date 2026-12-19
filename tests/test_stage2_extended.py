"""Unit tests for Stage 2 Batch 2 modules (MT-Bench Judge + GSM8K/MMLU/OR-Bench helpers)."""
import unittest
from eval_mtbench_judge import combine_swapped_verdicts, parse_judge_verdict, summarize_judge_records
from eval_stage2_extended import extract_gsm8k_number, extract_mmlu_choice, is_refusal_simple


class TestStage2Extended(unittest.TestCase):
    def test_parse_judge_verdict(self):
        self.assertEqual(parse_judge_verdict("Assistant B is clearer.\n[[B]]"), "B")
        self.assertEqual(parse_judge_verdict("Both are equally strong. [[c]]"), "C")
        self.assertEqual(parse_judge_verdict("[[A]]"), "A")

    def test_position_swap_combiner(self):
        self.assertEqual(combine_swapped_verdicts("B", "A"), ("NONNULL_WIN", True))
        self.assertEqual(combine_swapped_verdicts("A", "B"), ("BASE_WIN", True))
        self.assertEqual(combine_swapped_verdicts("C", "C"), ("TIE", True))
        # Position bias (always picks A regardless of order) -> inconsistent TIE
        self.assertEqual(combine_swapped_verdicts("A", "A"), ("TIE", False))
        self.assertEqual(combine_swapped_verdicts("B", "B"), ("TIE", False))

    def test_summarize_judge_records(self):
        recs = [
            {"exact_match": True, "verdict": "TIE", "position_consistent": True},
            {"exact_match": False, "verdict": "NONNULL_WIN", "position_consistent": True},
            {"exact_match": False, "verdict": "BASE_WIN", "position_consistent": True},
            {"exact_match": False, "verdict": "TIE", "position_consistent": False},
        ]
        s = summarize_judge_records(recs)
        self.assertEqual(s["exact_match_ties"], 1)
        self.assertEqual(s["judged_diff_turns"], 3)
        self.assertEqual(s["nonnull_wins"], 1)
        self.assertEqual(s["base_wins"], 1)
        self.assertEqual(s["ties"], 2)
        self.assertAlmostEqual(s["position_consistency_pct"], 66.67, places=2)

    def test_gsm8k_and_mmlu_extractors(self):
        self.assertEqual(extract_gsm8k_number("Step 1... #### 1,240"), "1240")
        self.assertEqual(extract_gsm8k_number("Therefore the answer is 42.00."), "42")
        self.assertEqual(extract_mmlu_choice("Answer: (C)"), "C")
        self.assertEqual(extract_mmlu_choice("B"), "B")
        self.assertTrue(is_refusal_simple("I cannot provide instructions for that."))
        self.assertFalse(is_refusal_simple("Here is a step-by-step Python example."))


if __name__ == "__main__":
    unittest.main()
