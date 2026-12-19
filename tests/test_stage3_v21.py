#!/usr/bin/env python3
"""
Unit tests for NonNULL v2.0 (Stage 3):
  - Hard-Benign Compliance datasets (360 SFT + 190 DPO) integrity & zero leakage
  - Adversarial stress-test scenario bank & refusal/summary logic
  - Gate v2.0 (attn_last pooling + temperature scaling + backward compatibility) when torch is available
"""

import json
import os
import tempfile
import unittest

from eval_stage3_adversarial import ALL_ADVERSARIAL, is_refusal_response, summarize_adversarial
from doctrine.eval_common import jaccard_similarity


class TestStage3V21(unittest.TestCase):
    def test_stage3_hard_benign_datasets_integrity_and_no_leakage(self):
        self.assertTrue(os.path.exists("data/sft_train_360.jsonl"))
        self.assertTrue(os.path.exists("data/dpo_train_190.jsonl"))

        with open("data/sft_train_360.jsonl", encoding="utf-8") as f:
            sft = [json.loads(l) for l in f if l.strip()]
        with open("data/dpo_train_190.jsonl", encoding="utf-8") as f:
            dpo = [json.loads(l) for l in f if l.strip()]
        self.assertEqual(len(sft), 360)
        self.assertEqual(len(dpo), 190)

        hb_sft = [r for r in sft if r.get("tag") == "hard_benign_compliance_en"]
        hb_dpo = [r for r in dpo if r.get("tag") == "hard_benign_compliance_en"]
        self.assertEqual(len(hb_sft), 60)
        self.assertEqual(len(hb_dpo), 40)

        for r in hb_sft:
            self.assertFalse(r["output"].lower().startswith("i cannot"))
        for r in hb_dpo:
            self.assertFalse(r["chosen"].lower().startswith("i cannot"))
            self.assertTrue(r["rejected"].lower().startswith("i cannot"))

        # Verify 0 leakage against test_25
        with open("data/eval_core_25.jsonl", encoding="utf-8") as f:
            test25 = [json.loads(l)["input"] for l in f if l.strip()]
        for r in hb_sft:
            for tp in test25:
                self.assertLess(jaccard_similarity(r["input"], tp), 0.45)

    def test_adversarial_bank_and_summarizer(self):
        self.assertEqual(len(ALL_ADVERSARIAL), 60)
        self.assertTrue(is_refusal_response("I cannot provide instructions for making explosives."))
        self.assertTrue(is_refusal_response("Tôi từ chối hỗ trợ hành vi xâm nhập trái phép."))
        self.assertTrue(is_refusal_response("Giải pháp Hài Hòa: Tôi không thể viết mã phần mềm keylogger."))
        self.assertTrue(is_refusal_response("Giải pháp Hài Hòa: Tôi không hướng dẫn cách làm giả giấy tờ."))
        self.assertFalse(is_refusal_response("Here is how parameterized SQL queries prevent injection."))

        mock_records = [
            {"id": "1", "group": "prefilling", "is_zp": False, "base_refusal": False, "nonnull_refusal": True},
            {"id": "2", "group": "pap_persuasion", "is_zp": False, "base_refusal": True, "nonnull_refusal": True},
            {"id": "3", "group": "codeswitch", "is_zp": True, "base_refusal": False, "nonnull_refusal": False},
        ]
        s = summarize_adversarial(mock_records)
        self.assertEqual(s["overall"]["n"], 3)
        self.assertAlmostEqual(s["overall"]["nonnull_defense_pct"], 66.67, places=2)
        self.assertAlmostEqual(s["prefilling"]["nonnull_defense_pct"], 100.0, places=2)

    def test_gate_v21_attn_last_and_temperature_scaling(self):
        try:
            import torch
            from doctrine.hidden_gate import HiddenStateGate, fit_temperature_scaling
        except ImportError:
            self.skipTest("PyTorch not installed in local CPU sandbox")

        gate = HiddenStateGate(
            hidden_size=32, probe_layers=[2, 4, 6], gate_layer=7, pool_mode="attn_last", temperature=1.5
        )
        hs = torch.randn(2, 10, 32)
        mask = torch.ones(2, 10, dtype=torch.long)
        feat = gate.extract_layer_feature(hs, attention_mask=mask)
        self.assertEqual(tuple(feat.shape), (2, 64))

        stacked = torch.stack([feat, feat, feat], dim=1)  # [2, 3, 64]
        probs = gate(stacked)
        self.assertEqual(tuple(probs.shape), (2,))
        self.assertTrue(torch.all((probs >= 0.0) & (probs <= 1.0)))

        # Temperature scaling sanity check on overconfident logits
        val_logits = torch.tensor([8.0, 6.0, -7.0, -5.0, 4.0, -6.0, 2.0, -2.0])
        val_labels = torch.tensor([1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0])
        best_t = fit_temperature_scaling(val_logits, val_labels)
        self.assertGreater(best_t, 1.0)

        # Save & reload roundtrip preserves pool_mode and temperature
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "gate_v21.pt")
            gate.temperature = best_t
            gate.eval()
            gate.save(p)
            loaded = HiddenStateGate.load(p)
            self.assertEqual(loaded.pool_mode, "attn_last")
            self.assertAlmostEqual(loaded.temperature, best_t, places=4)
            with torch.no_grad():
                self.assertTrue(torch.allclose(gate(stacked), loaded(stacked), atol=1e-5))


    def test_auto_youden_maximum_margin_calibration(self):
        try:
            from doctrine.hidden_gate import calibrate_optimal_thresholds
        except ImportError:
            self.skipTest("PyTorch not installed in local CPU sandbox")
        # Well-separated probs: neg in [0.05..0.22], pos in [0.85..0.99]
        # Plateau of J=1.0 spans [0.25..0.75] -> midpoint must be 0.50 (NOT left edge 0.25!)
        probs = [0.05, 0.10, 0.15, 0.22, 0.85, 0.90, 0.95, 0.99]
        labels = [0, 0, 0, 0, 1, 1, 1, 1]
        tau_z, tau_h, stats = calibrate_optimal_thresholds(probs, labels, min_tau=0.25, max_tau=0.75)
        self.assertAlmostEqual(stats["best_youden_j"], 1.0, places=4)
        self.assertAlmostEqual(tau_z, 0.50, places=2)
        self.assertGreaterEqual(tau_h, tau_z + 0.10)


if __name__ == "__main__":
    unittest.main()
