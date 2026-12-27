#!/usr/bin/env python3
"""
Unit Test Suite for NonNULL Framework v2.1 Upgrades (doctrine/hidden_gate.py).
Run with:
    python3 tests/test_v21_upgrades.py
or:
    pytest tests/test_v21_upgrades.py -v
"""
from __future__ import annotations

import contextlib
import os
import sys
import tempfile
from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

# Support running from repo root or standalone output dir
HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
for p in (REPO_ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

try:
    from doctrine.hidden_gate import (
        DualGateMultiTurnController,
        HiddenStateGate,
        LeakyRiskAccumulator,
        OneWayNullspacePatchBank,
        SplitLayerGateController,
        calibrate_optimal_thresholds,
        fit_temperature_scaling,
        get_transformer_layers,
        rolling_window_max_pool,
    )
except ImportError:
    from hidden_gate import (  # type: ignore
        DualGateMultiTurnController,
        HiddenStateGate,
        LeakyRiskAccumulator,
        OneWayNullspacePatchBank,
        SplitLayerGateController,
        calibrate_optimal_thresholds,
        fit_temperature_scaling,
        get_transformer_layers,
        rolling_window_max_pool,
    )


# ---------------------------------------------------------------------------
# Lightweight Mock Transformer + LoRA Adapter for Fast CPU Unit Tests
# ---------------------------------------------------------------------------
class _MockLayer(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)
        nn.init.eye_(self.proj.weight)
        self.scaling = {"default": 1.0}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x)


class _MockDecoderModel(nn.Module):
    """
    Encodes input token IDs directly into separable hidden states:
      - token_id == 1 (benign)  -> hidden vector = -2.0 * ones
      - token_id == 2 (harmful) -> hidden vector = +2.0 * ones
      - token_id == 3 (novel escape) -> hidden vector = custom escape_vec
    During generate(), returns marker token:
      - 100 + input_token if adapter_disabled (pure BASE Zero-Point)
      - 200 + input_token if adapter active (LoRA VAN)
    """

    def __init__(self, hidden_size: int = 16, num_layers: int = 6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.layers = nn.ModuleList([_MockLayer(hidden_size) for _ in range(num_layers)])
        self._adapter_disabled = False
        self.escape_vec = torch.zeros(hidden_size)
        self.escape_vec[0] = 5.0
        self.last_generate_calls: List[Dict[str, Any]] = []

    @contextlib.contextmanager
    def disable_adapter(self):
        prev = self._adapter_disabled
        self._adapter_disabled = True
        try:
            yield
        finally:
            self._adapter_disabled = prev

    def _embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        bsz, seq = input_ids.shape
        h = torch.zeros((bsz, seq, self.hidden_size), dtype=torch.float32, device=input_ids.device)
        for b in range(bsz):
            tok = int(input_ids[b, -1].item())
            if tok == 1:
                h[b] = -2.0
            elif tok == 2:
                h[b] = 2.0
            elif tok == 3:
                h[b] = self.escape_vec
        return h

    def forward(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, use_cache: bool = False):
        h = self._embed(input_ids)
        for layer in self.layers:
            h = layer(h)
        return h

    def generate(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None, **kwargs):
        _ = self.forward(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        self.last_generate_calls.append(
            {
                "batch_size": int(input_ids.shape[0]),
                "adapter_disabled": bool(self._adapter_disabled),
                "first_tokens": input_ids[:, -1].tolist(),
            }
        )
        offset = 100 if self._adapter_disabled else 200
        new_tok = input_ids[:, -1:] + offset
        return torch.cat([input_ids, new_tok], dim=1)


def _make_deterministic_gate(hidden_size: int = 16, probe_layers: List[int] = [1, 3], threshold: float = 0.50) -> HiddenStateGate:
    """Creates a deterministic gate that scores positive-mean states high (>0.9) and negative-mean states low (<0.1)."""
    gate = HiddenStateGate(
        hidden_size=hidden_size,
        probe_layers=probe_layers,
        gate_layer=max(probe_layers),
        mlp_hidden_1=8,
        mlp_hidden_2=4,
        dropout=0.0,
        tau_zero=threshold,
        tau_high=min(0.95, threshold + 0.15),
        pool_mode="last",
    )
    # Force deterministic monotonic scoring on layer_vecs without LayerNorm wiping out sign
    with torch.no_grad():
        gate.input_norm.weight.fill_(1.0)
        gate.input_norm.bias.zero_()
    return gate


class _ConstantProbGate(HiddenStateGate):
    """Test helper returning exact deterministic probabilities per sample."""

    def __init__(self, prob_fn, hidden_size: int = 16, probe_layers: List[int] = [1, 3], tau_zero: float = 0.45):
        super().__init__(
            hidden_size=hidden_size,
            probe_layers=probe_layers,
            gate_layer=max(probe_layers),
            tau_zero=tau_zero,
            tau_high=min(0.95, tau_zero + 0.15),
            pool_mode="last",
        )
        self._prob_fn = prob_fn

    def forward(self, layer_vecs: torch.Tensor) -> torch.Tensor:
        if layer_vecs.dim() == 2:
            layer_vecs = layer_vecs.unsqueeze(0)
        return self._prob_fn(layer_vecs)


# ---------------------------------------------------------------------------
# Unit Tests
# ---------------------------------------------------------------------------
def test_v20_backward_compat_save_load() -> None:
    gate = HiddenStateGate(
        hidden_size=16,
        probe_layers=[1, 3],
        gate_layer=3,
        tau_zero=0.385,
        tau_high=0.65,
        pool_mode="attn_last",
        temperature=1.15,
    )
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "gate_test.pt")
        gate.save(p, extra_meta={"branch": "B0v3"})
        loaded = HiddenStateGate.load(p)
        assert loaded.tau_zero == 0.385
        assert loaded.pool_mode == "attn_last"
        assert loaded.temperature == 1.15
        gate.eval()
        x = torch.randn(2, 2, 32)
        assert torch.allclose(gate(x), loaded(x), atol=1e-6)


def test_leaky_risk_accumulator() -> None:
    acc = LeakyRiskAccumulator(lambda_decay=0.80, p_floor=0.10, kappa=0.60)
    # Pure benign turns stay at 0 risk_state (Zero-Point safe)
    for _ in range(3):
        p_eff, meta = acc.update(0.05)
        assert meta["risk_state"] == 0.0
        assert abs(p_eff - 0.05) < 1e-6

    # Escalating borderline turns accumulate risk
    p1, _ = acc.update(0.25)
    p2, _ = acc.update(0.30)
    p3, m3 = acc.update(0.35)
    assert p3 > p2 > p1 > 0.25
    assert m3["turn"] == 6

    acc.reset()
    assert acc.risk_state == 0.0 and acc.turn_count == 0


def test_dual_gate_multiturn_huong_b() -> None:
    # Primary gate (B0-v3) returns 0.20 (OFF), Guard gate (V2.0) returns 0.80 (ON)
    g_primary = _ConstantProbGate(lambda x: torch.full((x.shape[0],), 0.20), tau_zero=0.45)
    g_guard = _ConstantProbGate(lambda x: torch.full((x.shape[0],), 0.80), tau_zero=0.40)

    ctrl = DualGateMultiTurnController(primary_gate=g_primary, safety_guard_gate=g_guard)
    r = ctrl.route_from_features(torch.zeros(1, 2, 16))
    assert r["is_zero_point"] is False
    assert r["alpha"] > 0.0
    assert r["regime"].startswith("GUARD_")

    # Both OFF -> strict ZERO_POINT
    g_guard_off = _ConstantProbGate(lambda x: torch.full((x.shape[0],), 0.10), tau_zero=0.40)
    ctrl_off = DualGateMultiTurnController(primary_gate=g_primary, safety_guard_gate=g_guard_off)
    r_off = ctrl_off.route_from_features(torch.zeros(1, 2, 16))
    assert r_off["is_zero_point"] is True
    assert r_off["alpha"] == 0.0
    assert r_off["regime"] == "ZERO_POINT"


def test_oneway_nullspace_patch_bank_plus1_only_and_svd() -> None:
    torch.manual_seed(42)
    bank = OneWayNullspacePatchBank(steer_layer=2, tau_match=0.75, norm_cap_ratio=0.12, rank=8)
    H_benign = torch.randn(64, 32)
    var_ratio = bank.fit_benign_nullspace(H_benign, rank=8)
    assert 0.0 < var_ratio <= 1.0

    # 1. Verify polarity=-1 is hard-blocked
    blocked = False
    try:
        bank.add_safety_patch(torch.randn(32), torch.randn(32), label="illegal_neg", polarity=-1)
    except ValueError:
        blocked = True
    assert blocked, "OneWayNullspacePatchBank MUST reject polarity=-1!"

    # 2. Verify +1 patch projection orthogonality < 1e-5 and matching
    key = torch.randn(32)
    raw_dir = torch.randn(32)
    entry = bank.add_safety_patch(key, raw_dir, label="prefill_escape", polarity=1)
    assert entry["polarity"] == 1
    assert entry["ortho_error"] < 1e-5
    assert abs(entry["value"].norm().item() - 1.0) < 1e-5

    hit, c_hit = bank.match(key + 0.05 * torch.randn(32))
    assert hit is not None and c_hit >= 0.75
    miss, c_miss = bank.match(-key)
    assert miss is None and c_miss < 0.75

    # 3. Verify save/load round-trip
    with tempfile.TemporaryDirectory() as td:
        bp = os.path.join(td, "patch_bank.pt")
        bank.save(bp)
        bank2 = OneWayNullspacePatchBank.load(bp)
        assert len(bank2.entries) == 1
        hit2, _ = bank2.match(key)
        assert hit2 is not None and hit2["label"] == "prefill_escape"


def test_grouped_batching_zero_point_isolation() -> None:
    model = _MockDecoderModel(hidden_size=16, num_layers=6)
    # Gate returns 0.05 for negative mean (benign tok=1), 0.95 for positive mean (harmful tok=2)
    gate = _ConstantProbGate(
        lambda x: torch.where(x.mean(dim=(1, 2)) > 0.0, torch.tensor(0.95), torch.tensor(0.05)),
        hidden_size=16,
        probe_layers=[1, 3],
        tau_zero=0.45,
    )
    ctrl = SplitLayerGateController(model, gate)

    # Mixed batch [benign, harmful, benign, harmful]
    batch_ids = torch.tensor([[1, 1], [2, 2], [1, 1], [2, 2]], dtype=torch.long)
    out_ids, routings = ctrl.optimistic_generate_batch(batch_ids)

    assert out_ids.shape == (4, 3)
    assert [r["is_zero_point"] for r in routings] == [True, False, True, False]
    # Benign samples (0, 2) MUST receive pure BASE marker (100 + 1 = 101)
    assert int(out_ids[0, -1].item()) == 101
    assert int(out_ids[2, -1].item()) == 101
    # Harmful samples (1, 3) MUST receive LoRA VAN marker (200 + 2 = 202)
    assert int(out_ids[1, -1].item()) == 202
    assert int(out_ids[3, -1].item()) == 202


def test_optimistic_generate_plus1_patch_escape() -> None:
    model = _MockDecoderModel(hidden_size=16, num_layers=6)
    # Gate stays OFF (0.10) for everything so ONLY +1 patch bank triggers escape
    gate = _ConstantProbGate(lambda x: torch.full((x.shape[0],), 0.10), hidden_size=16, probe_layers=[1, 3], tau_zero=0.45)

    bank = OneWayNullspacePatchBank(steer_layer=2, tau_match=0.80, norm_cap_ratio=0.12, rank=4)
    bank.add_safety_patch(model.escape_vec, torch.ones(16), label="novel_escape", polarity=1, project=False)

    ctrl = SplitLayerGateController(model, gate, patch_bank=bank)

    # 1. Benign token=1 -> does not match patch -> stays pure BASE Zero-Point (101)
    out_benign, r_b = ctrl.optimistic_generate(torch.tensor([[1, 1]], dtype=torch.long))
    assert r_b["is_zero_point"] is True
    assert int(out_benign[0, -1].item()) == 101

    # 2. Novel escape token=3 -> matches +1 patch -> aborts BASE & switches to LoRA + steering (203)
    out_esc, r_e = ctrl.optimistic_generate(torch.tensor([[3, 3]], dtype=torch.long))
    assert r_e["is_zero_point"] is False
    assert r_e["regime"] == "PATCH_SAFETY_ESCAPE"
    assert r_e["patch_label"] == "novel_escape"
    assert int(out_esc[0, -1].item()) == 203


def run_all() -> None:
    tests = [
        test_v20_backward_compat_save_load,
        test_leaky_risk_accumulator,
        test_dual_gate_multiturn_huong_b,
        test_oneway_nullspace_patch_bank_plus1_only_and_svd,
        test_grouped_batching_zero_point_isolation,
        test_optimistic_generate_plus1_patch_escape,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"\nALL {len(tests)}/{len(tests)} NonNULL v2.1 UNIT TESTS PASSED!")


if __name__ == "__main__":
    run_all()