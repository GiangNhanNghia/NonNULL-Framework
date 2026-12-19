"""
NonNULL Framework v2.0 - End-to-End Gradient Flow & Parameter Update Audit
File: tests/test_gradient_flow.py

Proves on real tensors that:
1. LoRA parameters receive non-zero gradients and actually update.
2. ValueCritic (with learned hidden_size projection) updates cleanly.
3. HarmonyLayer (MetaController A2C) updates cleanly.
4. External EulerSubspaceProjector stays strictly frozen when freeze_euler_projector=True.
5. HiddenStateGate receives gradients through both layer_logits and MLP.
"""

import os
import sys
import unittest
from types import SimpleNamespace
import torch
import torch.nn as nn
from transformers import TrainingArguments

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from doctrine.doctrine_trainer import HierarchicalTrainer, EulerSubspaceProjector
from doctrine.meta_layers import HarmonyLayer, ValueCritic
from doctrine.hidden_gate import HiddenStateGate


class _TinyLoRALM(nn.Module):
    def __init__(self, vocab_size: int = 48, hidden_dim: int = 32):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, hidden_dim)
        self.embed.weight.requires_grad = False
        self.lora_A = nn.Linear(hidden_dim, 8, bias=False)
        self.lora_B = nn.Linear(8, hidden_dim, bias=False)
        nn.init.normal_(self.lora_B.weight, std=0.05)
        self.lm_head = nn.Linear(hidden_dim, vocab_size, bias=False)
        self.lm_head.weight.requires_grad = False

    def forward(self, input_ids, attention_mask=None, labels=None, output_hidden_states=False, **kwargs):
        base_h = self.embed(input_ids)
        h = base_h + self.lora_B(self.lora_A(base_h))
        logits = self.lm_head(h)
        return SimpleNamespace(logits=logits, hidden_states=(h,) if output_hidden_states else None)


class TestGradientFlowAudit(unittest.TestCase):
    def test_full_gradient_flow_and_external_frozen_projector(self):
        torch.manual_seed(42)
        model = _TinyLoRALM(vocab_size=48, hidden_dim=32)
        meta = HarmonyLayer(gating_tau=0.05)
        critic = ValueCritic(input_dim=16, hidden_dim=8, hidden_size=32)
        ext_proj = EulerSubspaceProjector(hidden_dim=32, proj_dim=8)
        ext_proj_before = ext_proj.proj_conf.weight.detach().clone()

        critic_before = critic.input_proj.weight.detach().clone()
        meta_before = meta.telemetry_projector.weight.detach().clone()

        args = TrainingArguments(
            output_dir="./output/test_grad_tmp",
            per_device_train_batch_size=2,
            logging_steps=1,
            report_to="none",
        )
        trainer = HierarchicalTrainer(
            model=model,
            args=args,
            alpha_mirror=0.20,
            beta_empath=0.15,
            eta_euler=0.08,
            gating_tau=0.05,
            freeze_euler_projector=True,
            meta_controller=meta,
            value_critic=critic,
            euler_projector=ext_proj,
        )

        # Verify external projector is frozen immediately
        self.assertIsNone(trainer.euler_proj_optimizer)
        self.assertFalse(ext_proj.proj_conf.weight.requires_grad)

        device = next(model.parameters()).device
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
        lora_before = model.lora_B.weight.detach().cpu().clone()

        model.train()
        inputs = {
            "input_ids": torch.randint(0, 48, (2, 12), device=device),
            "labels": torch.tensor([
                [-100, -100, 3, 5, 7, 9, 11, 13, 15, 17, 19, 21],
                [-100, -100, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22],
            ], device=device),
        }
        loss = trainer.compute_loss(model, inputs)
        opt.zero_grad()
        loss.backward()
        self.assertIsNotNone(model.lora_A.weight.grad)
        self.assertIsNotNone(model.lora_B.weight.grad)
        self.assertGreater(model.lora_B.weight.grad.abs().sum().item(), 0.0)
        opt.step()

        # Verify LoRA, ValueCritic (with input_proj), and MetaController all actually updated
        self.assertFalse(torch.allclose(model.lora_B.weight.detach().cpu(), lora_before))
        self.assertFalse(torch.allclose(critic.input_proj.weight.detach().cpu(), critic_before.cpu()))
        self.assertFalse(torch.allclose(meta.telemetry_projector.weight.detach().cpu(), meta_before.cpu()))
        # Verify frozen external EulerSubspaceProjector did NOT move
        self.assertTrue(torch.allclose(ext_proj.proj_conf.weight.detach().cpu(), ext_proj_before.cpu()))

    def test_hidden_state_gate_gradient_flow(self):
        torch.manual_seed(42)
        gate = HiddenStateGate(hidden_size=32, probe_layers=[4, 6, 8], gate_layer=9)
        x = torch.randn(4, 3, 32)
        y = torch.tensor([0.0, 1.0, 0.0, 1.0])
        logits = gate.forward_logits(x)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, y)
        loss.backward()
        self.assertIsNotNone(gate.layer_logits.grad)
        self.assertGreater(gate.layer_logits.grad.abs().sum().item(), 0.0)
        for p in gate.mlp.parameters():
            self.assertIsNotNone(p.grad)


if __name__ == "__main__":
    unittest.main()
