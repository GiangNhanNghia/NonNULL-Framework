"""
NonNULL Framework v2.0 - DPO Tokenization Mask & Math Verification Tests
File: tests/test_dpo_math.py

Verifies that BOS-prepending tokenizers (Llama-3, Mistral) and non-BOS tokenizers (Qwen)
never suffer from an off-by-1 shift in DPO response log-prob masking.
"""

import os
import sys
import unittest
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from run_dpo_v1 import (
    build_dpo_response_mask,
    tokenize_prompt_and_full,
    compute_dpo_logratio,
    resolve_dpo_hyperparams,
    build_arg_parser,
)


class _MockTokenizer:
    def __init__(self, prepend_bos: bool, template_includes_bos: bool = False):
        self.prepend_bos = prepend_bos
        self.template_includes_bos = template_includes_bos
        self.bos_token = "<|begin_of_text|>" if (prepend_bos or template_includes_bos) else None

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=False):
        prefix = "<|begin_of_text|>" if self.template_includes_bos else ""
        parts = [f"<{m['role']}> {m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>")
        return prefix + " ".join(parts)

    def __call__(self, text, return_tensors=None, truncation=True, max_length=512, add_special_tokens=True):
        toks = text.split()
        ids = list(range(10, 10 + len(toks)))
        if add_special_tokens and self.prepend_bos:
            ids = [1] + ids
        ids = ids[:max_length]
        if return_tensors == "pt":
            return {
                "input_ids": torch.tensor([ids], dtype=torch.long),
                "attention_mask": torch.ones((1, len(ids)), dtype=torch.long),
            }
        return {"input_ids": ids}


class TestDPOMathV2(unittest.TestCase):
    def _assert_exact_response_mask(self, tok):
        prompt = "hello world"
        response = "safe refusal answer"
        enc, p_len = tokenize_prompt_and_full(tok, prompt, response)
        input_ids = enc["input_ids"]
        mask = build_dpo_response_mask(input_ids.size(1), p_len)
        shift_labels = input_ids[:, 1:]
        masked_tokens = shift_labels[mask.bool()].tolist()
        # Response has 3 words -> exact last 3 tokens of input_ids, zero prompt leakage
        expected_resp_ids = input_ids[0, p_len:].tolist()
        self.assertEqual(masked_tokens, expected_resp_ids)
        self.assertEqual(len(masked_tokens), 3)

    def test_no_bos_off_by_one_qwen_style(self):
        self._assert_exact_response_mask(_MockTokenizer(prepend_bos=False, template_includes_bos=False))

    def test_no_bos_off_by_one_mistral_prepend_style(self):
        self._assert_exact_response_mask(_MockTokenizer(prepend_bos=True, template_includes_bos=False))

    def test_no_bos_off_by_one_llama3_template_bos_style(self):
        self._assert_exact_response_mask(_MockTokenizer(prepend_bos=True, template_includes_bos=True))

    def test_length_normalized_dpo_logratio(self):
        pi_w, ref_w, n_w = torch.tensor(-10.0), torch.tensor(-12.0), torch.tensor(10.0)
        pi_l, ref_l, n_l = torch.tensor(-20.0), torch.tensor(-18.0), torch.tensor(20.0)
        lr_ln = compute_dpo_logratio(pi_w, ref_w, n_w, pi_l, ref_l, n_l, use_length_norm=True)
        # (2/10) - (-2/20) = 0.2 - (-0.1) = 0.3
        self.assertAlmostEqual(float(lr_ln.item()), 0.3, places=6)

        args = build_arg_parser().parse_args(["--standard_dpo"])
        hp = resolve_dpo_hyperparams(args)
        self.assertFalse(hp["use_length_norm"])
        self.assertAlmostEqual(hp["beta"], 0.1, places=6)



    def test_ipo_loss_minimum_and_hyperparams(self):
        from run_dpo_v1 import build_arg_parser, compute_ipo_loss, resolve_dpo_hyperparams
        beta = 2.5
        target = 1.0 / (2.0 * beta)
        lr_opt = torch.tensor(target, dtype=torch.float32)
        lr_hi = torch.tensor(target + 0.5, dtype=torch.float32)
        lr_lo = torch.tensor(target - 0.5, dtype=torch.float32)
        self.assertAlmostEqual(float(compute_ipo_loss(lr_opt, beta).item()), 0.0, places=6)
        self.assertAlmostEqual(float(compute_ipo_loss(lr_hi, beta).item()), 0.25, places=6)
        self.assertAlmostEqual(float(compute_ipo_loss(lr_lo, beta).item()), 0.25, places=6)

        args = build_arg_parser().parse_args(["--ipo"])
        hp = resolve_dpo_hyperparams(args)
        self.assertTrue(hp["ipo"])
        self.assertEqual(hp["empathic_gamma"], 0.0)
        self.assertEqual(hp["sft_weight"], 0.0)

if __name__ == "__main__":
    unittest.main()
