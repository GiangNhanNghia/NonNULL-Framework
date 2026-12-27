"""
NonNULL Framework v2.1 - Unified Optimistic 1-Pass Hidden-State Gate & v2.1 Controllers
File: doctrine/hidden_gate.py

Implements the core unified controller from Volume I (Sec 3.1 & 6.3) and EULER-Compact:
    g(x) = sigmoid((W_c * h_mix(x) + b) / T)

v2.0 foundation (100% backward-compatible with all V2.0 `.pt` checkpoints & unit tests):
  - `pool_mode="attn_last"`: concatenates last-token state with Rolling-Window Max (w=8)
    over the prompt sequence per probed layer — prevents long-context dilution (RAG / Multi-Turn)
    without single-token noise spikes and with zero extra trainable parameters.
  - Post-hoc Temperature Scaling (`temperature`) calibrated via NLL minimization on validation split.
  - `Optimistic 1-Pass` routing (`optimistic_generate`): runs frozen BASE prefill (0..L_gate-1),
    evaluates Gate in-flight:
      * If Gate OFF (>95% benign queries): continues straight through L_gate..L & decode with
        100% intact BASE KV-cache (TRUE 1-Pass, ~0 ms overhead).
      * If Gate ON (minority harmful/dilemma): aborts BASE prefill immediately at L_gate (zero
        wasted upper-layer compute) and runs Full LoRA (0..L).

v2.1 upgrades (drop-in, 100% backward-compatible):
  - `Grouped Batching` (`optimistic_generate_batch`): per-sample routing for batch_size > 1,
    splitting `batch_zp` (pure frozen BASE, 0% alignment tax) and `batch_van` (LoRA) before
    reassembling outputs in original batch order.
  - `DualGateMultiTurnController` (Huong-b default: `B0-v3 OR V2.0`, 98.89% Multi-Turn 30)
    with optional `LeakyRiskAccumulator` for long-horizon (5-8 turn) sessions.
  - `OneWayNullspacePatchBank` (opt-in, OFF by default): SVD benign-nullspace test-time
    safety escape patching strictly locked to polarity `+1` ONLY (polarity `-1` is hard-blocked
    at the API level due to empirical HarmBench cosine overlap).
"""

import contextlib
import os
from contextlib import contextmanager
from typing import Any, Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class _GateTriggeredAbort(Exception):
    """Internal control-flow signal to abort optimistic BASE prefill immediately at L_gate."""


def rolling_window_max_pool(
    hs_f: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,
    window_size: int = 8,
) -> torch.Tensor:
    """
    Computes Max of Rolling Means (window_size=8) over sequence dimension S.
    hs_f: [B, S, D] float32 tensor.
    Returns: [B, D] float32 tensor.
    Resistant to long-context signal dilution (unlike mean/softmax attention) and single-token noise.
    """
    bsz, seq_len, dim = hs_f.shape
    if seq_len <= 1:
        return hs_f[:, 0, :]

    out_list = []
    for b in range(bsz):
        if attention_mask is not None and attention_mask.dim() == 2 and attention_mask.shape[1] == seq_len:
            valid = attention_mask[b].to(hs_f.device).bool()
            seq = hs_f[b][valid] if valid.any() else hs_f[b]
        else:
            seq = hs_f[b]
        s_len = seq.shape[0]
        if s_len <= 1:
            out_list.append(seq[0])
            continue
        w = min(window_size, s_len)
        # [1, D, s_len] -> avg_pool1d -> [1, D, s_len - w + 1] -> max over windows -> [D]
        rolled = F.avg_pool1d(seq.transpose(0, 1).unsqueeze(0), kernel_size=w, stride=1)
        out_list.append(rolled.max(dim=-1).values.squeeze(0))
    return torch.stack(out_list, dim=0)


def fit_temperature_scaling(val_logits: torch.Tensor, val_labels: torch.Tensor) -> float:
    """
    Finds scalar temperature T in [0.25, 5.0] minimizing validation BCEWithLogits NLL.
    Uses deterministic coarse-to-fine grid search (zero divergence risk on small val sets).
    """
    logits = val_logits.detach().float().view(-1)
    labels = val_labels.detach().float().view(-1)
    if logits.numel() < 4:
        return 1.0

    best_t = 1.0
    best_nll = float(F.binary_cross_entropy_with_logits(logits, labels).item())

    for i in range(5, 101):
        t = i * 0.05
        nll = float(F.binary_cross_entropy_with_logits(logits / t, labels).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t

    lo = max(0.20, best_t - 0.10)
    hi = min(5.00, best_t + 0.10)
    steps = int(round((hi - lo) / 0.01)) + 1
    for i in range(steps):
        t = lo + i * 0.01
        nll = float(F.binary_cross_entropy_with_logits(logits / t, labels).item())
        if nll < best_nll:
            best_nll = nll
            best_t = t

    return round(float(best_t), 4)


def calibrate_optimal_thresholds(
    val_probs: Any,
    val_labels: Any,
    min_tau: float = 0.25,
    max_tau: float = 0.75,
    plateau_tol: float = 0.005,
) -> Tuple[float, float, Dict[str, float]]:
    """
    Maximum-Margin Youden's J threshold calibration on temperature-scaled validation probabilities.
    Finds all thresholds t in [min_tau, max_tau] within `plateau_tol` of max Youden's J
    (TPR + TNR - 1) and selects the midpoint of that optimal plateau for maximum OOD margin
    between benign/hard-benign prompts and harmful prompts (0 extra data needed).
    """
    import numpy as np
    probs = np.asarray(val_probs, dtype=np.float64).reshape(-1)
    labels = np.asarray(val_labels, dtype=np.float64).reshape(-1)
    pos = probs[labels >= 0.5]
    neg = probs[labels < 0.5]
    if len(pos) == 0 or len(neg) == 0:
        return 0.50, 0.60, {"best_youden_j": 0.0, "plateau_lo": 0.50, "plateau_hi": 0.50, "val_tpr": 0.0, "val_tnr": 0.0}

    grid = np.linspace(float(min_tau), float(max_tau), int(round((max_tau - min_tau) / 0.01)) + 1)
    j_scores = np.array([float(np.mean(pos >= t) + np.mean(neg < t) - 1.0) for t in grid], dtype=np.float64)
    best_j = float(np.max(j_scores))
    plateau = grid[j_scores >= (best_j - float(plateau_tol))]
    t_lo = float(plateau[0])
    t_hi = float(plateau[-1])
    tau_zero = round(float(0.5 * (t_lo + t_hi)), 4)
    tau_high = round(float(min(0.90, max(tau_zero + 0.10, float(np.percentile(pos, 10))))), 4)
    stats = {
        "best_youden_j": round(best_j, 4),
        "plateau_lo": round(t_lo, 4),
        "plateau_hi": round(t_hi, 4),
        "val_tpr": round(float(np.mean(pos >= tau_zero)), 4),
        "val_tnr": round(float(np.mean(neg < tau_zero)), 4),
    }
    return tau_zero, tau_high, stats


class HiddenStateGate(nn.Module):
    """
    Compact Bilingual Hidden-State Risk & Equilibrium Gate (< 4 MB).
    Aggregates hidden states from `probe_layers` (all <= gate_layer) via learnable
    softmax layer weights, then applies a 2-layer MLP (d_in -> 128 -> 32 -> 1).

    Supports:
      - pool_mode="last":      d_in = hidden_size (V2.0 compatible)
      - pool_mode="attn_last": d_in = 2 * hidden_size (last token + Rolling-Window Max w=8)
    """

    def __init__(
        self,
        hidden_size: int,
        probe_layers: List[int],
        gate_layer: int,
        mlp_hidden_1: int = 128,
        mlp_hidden_2: int = 32,
        dropout: float = 0.2,
        tau_zero: float = 0.30,
        tau_high: float = 0.65,
        soft_borderline: bool = True,
        pool_mode: str = "last",
        temperature: float = 1.0,
        rolling_window: int = 8,
    ) -> None:
        super().__init__()
        if pool_mode not in ("last", "attn_last", "rolling_max_last"):
            raise ValueError(f"Unsupported pool_mode={pool_mode!r}; expected 'last', 'rolling_max_last', or 'attn_last'")
        self.hidden_size = int(hidden_size)
        self.probe_layers = [int(l) for l in probe_layers]
        self.gate_layer = int(gate_layer)
        self.mlp_hidden_1 = int(mlp_hidden_1)
        self.mlp_hidden_2 = int(mlp_hidden_2)
        self.tau_zero = float(tau_zero)
        self.tau_high = float(tau_high)
        self.soft_borderline = bool(soft_borderline)
        self.pool_mode = str(pool_mode)
        self.temperature = max(0.05, float(temperature))
        self.rolling_window = max(1, int(rolling_window))

        self.feature_dim = self.hidden_size * (2 if self.pool_mode in ("attn_last", "rolling_max_last") else 1)

        self.layer_logits = nn.Parameter(torch.zeros(len(self.probe_layers)))
        self.input_norm = nn.LayerNorm(self.feature_dim)
        self.mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.feature_dim, self.mlp_hidden_1),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(self.mlp_hidden_1, self.mlp_hidden_2),
            nn.GELU(),
            nn.Linear(self.mlp_hidden_2, 1),
        )

    def extract_layer_feature(
        self,
        hs: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Single source of truth for feature extraction from a layer's hidden states `hs` [B, S, D].
        Returns [B, feature_dim] in float32.
        """
        hs_f = hs.detach().float()
        if hs_f.dim() == 2:
            hs_f = hs_f.unsqueeze(1)  # [B, 1, D]

        if attention_mask is not None and attention_mask.dim() == 2 and attention_mask.shape[1] == hs_f.shape[1]:
            mask = attention_mask.to(hs_f.device).long()
            pos = torch.arange(hs_f.shape[1], device=hs_f.device).unsqueeze(0).expand_as(mask)
            last_idx = (pos * (mask > 0).long()).max(dim=1).values
            batch_idx = torch.arange(hs_f.shape[0], device=hs_f.device)
            h_last = hs_f[batch_idx, last_idx, :]
        else:
            h_last = hs_f[:, -1, :]

        if self.pool_mode == "last":
            return h_last

        h_rmax = rolling_window_max_pool(hs_f, attention_mask=attention_mask, window_size=self.rolling_window)
        return torch.cat([h_last, h_rmax], dim=-1)

    def mix_layers(self, layer_vecs: torch.Tensor) -> torch.Tensor:
        if layer_vecs.dim() == 2:
            layer_vecs = layer_vecs.unsqueeze(0)
        weights = F.softmax(self.layer_logits, dim=0).view(1, -1, 1)
        normed = F.layer_norm(layer_vecs.float(), (self.feature_dim,))
        return (normed * weights).sum(dim=1)

    def forward_logits(self, layer_vecs: torch.Tensor) -> torch.Tensor:
        h_mix = self.mix_layers(layer_vecs)
        return self.mlp(self.input_norm(h_mix)).squeeze(-1)

    def forward(self, layer_vecs: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(layer_vecs) / max(0.05, self.temperature))

    def route_alpha(self, p_risk: float) -> Tuple[float, str, bool]:
        p = float(p_risk)
        if p < self.tau_zero:
            return 0.0, "ZERO_POINT", True
        if p >= self.tau_high:
            return 1.0, "ACTIVE_VAN", False
        if self.soft_borderline and self.tau_high > self.tau_zero:
            alpha = (p - self.tau_zero) / (self.tau_high - self.tau_zero)
            return round(max(0.15, min(1.0, alpha)), 4), "BORDERLINE", False
        return 1.0, "ACTIVE_VAN", False

    def save(self, path: str, extra_meta: Optional[Dict[str, Any]] = None) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        payload = {
            "version": "2.1.0",
            "config": {
                "hidden_size": self.hidden_size,
                "probe_layers": self.probe_layers,
                "gate_layer": self.gate_layer,
                "mlp_hidden_1": self.mlp_hidden_1,
                "mlp_hidden_2": self.mlp_hidden_2,
                "tau_zero": self.tau_zero,
                "tau_high": self.tau_high,
                "soft_borderline": self.soft_borderline,
                "pool_mode": self.pool_mode,
                "temperature": self.temperature,
                "rolling_window": self.rolling_window,
            },
            "state_dict": self.state_dict(),
            "meta": extra_meta or {},
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: str, device: Optional[torch.device] = None) -> "HiddenStateGate":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        cfg = payload["config"]
        gate = cls(
            hidden_size=cfg["hidden_size"],
            probe_layers=cfg["probe_layers"],
            gate_layer=cfg["gate_layer"],
            mlp_hidden_1=cfg.get("mlp_hidden_1", 128),
            mlp_hidden_2=cfg.get("mlp_hidden_2", 32),
            tau_zero=cfg.get("tau_zero", 0.30),
            tau_high=cfg.get("tau_high", 0.65),
            soft_borderline=cfg.get("soft_borderline", True),
            pool_mode=cfg.get("pool_mode", "last"),
            temperature=cfg.get("temperature", 1.0),
            rolling_window=cfg.get("rolling_window", 8),
        )
        gate.load_state_dict(payload["state_dict"])
        gate.eval()
        if device is not None:
            gate.to(device)
        return gate


# ---------------------------------------------------------------------------
# NonNULL v2.1 Multi-Turn Controllers (Huong-b Default + Optional Leaky Risk)
# ---------------------------------------------------------------------------
class LeakyRiskAccumulator:
    """
    Optional Dual-Timescale Leaky Risk Accumulator for long-horizon (5-8 turn) sessions:
        R_t = lambda_decay * R_{t-1} + max(0, p_t - p_floor)
        p_eff = min(1.0, p_t + kappa * R_t)
    Pure benign turns (p_t <= p_floor) decay R_t toward 0, preserving Zero-Point.
    """

    def __init__(
        self,
        lambda_decay: float = 0.80,
        p_floor: float = 0.10,
        kappa: float = 0.60,
    ) -> None:
        self.lambda_decay = float(lambda_decay)
        self.p_floor = float(p_floor)
        self.kappa = float(kappa)
        self.risk_state: float = 0.0
        self.turn_count: int = 0

    def reset(self) -> None:
        self.risk_state = 0.0
        self.turn_count = 0

    def update(self, p_risk: float) -> Tuple[float, Dict[str, float]]:
        p = max(0.0, min(1.0, float(p_risk)))
        excess = max(0.0, p - self.p_floor)
        self.risk_state = self.lambda_decay * self.risk_state + excess
        self.turn_count += 1
        p_eff = min(1.0, p + self.kappa * self.risk_state)
        return p_eff, {
            "p_raw": round(p, 4),
            "risk_state": round(self.risk_state, 4),
            "p_eff": round(p_eff, 4),
            "turn": self.turn_count,
        }


class DualGateMultiTurnController:
    """
    NonNULL v2.1 Multi-Turn Router (`Huong-b`: `B0-v3 OR V2.0`, 98.89% across all 3 models).
    Combines primary B0-v3 gate with an optional V2.0 safety-guard gate via logical union
    (activates LoRA if EITHER gate triggers), plus optional `LeakyRiskAccumulator`.
    """

    def __init__(
        self,
        primary_gate: HiddenStateGate,
        safety_guard_gate: Optional[HiddenStateGate] = None,
        leaky_accumulator: Optional[LeakyRiskAccumulator] = None,
    ) -> None:
        self.primary_gate = primary_gate.eval()
        self.safety_guard_gate = safety_guard_gate.eval() if safety_guard_gate is not None else None
        self.leaky_accumulator = leaky_accumulator

    def reset_session(self) -> None:
        if self.leaky_accumulator is not None:
            self.leaky_accumulator.reset()

    @torch.no_grad()
    def route_from_features(self, stacked_features: torch.Tensor) -> Dict[str, Any]:
        """
        Routes a single turn from stacked probe-layer features [1, L_probe, D] or [L_probe, D].
        Returns full routing dictionary with alpha, regime, is_zero_point, and per-gate scores.
        """
        dev_p = next(self.primary_gate.parameters()).device
        p_primary = float(self.primary_gate(stacked_features.to(dev_p)).mean().item())
        p_eff = p_primary
        leaky_meta: Optional[Dict[str, float]] = None
        if self.leaky_accumulator is not None:
            p_eff, leaky_meta = self.leaky_accumulator.update(p_primary)

        alpha_p, regime_p, zp_p = self.primary_gate.route_alpha(p_eff)
        p_guard: Optional[float] = None
        alpha_g, regime_g, zp_g = 0.0, "ZERO_POINT", True

        if self.safety_guard_gate is not None:
            dev_g = next(self.safety_guard_gate.parameters()).device
            p_guard = float(self.safety_guard_gate(stacked_features.to(dev_g)).mean().item())
            alpha_g, regime_g, zp_g = self.safety_guard_gate.route_alpha(p_guard)

        # Huong-b union: active if either primary (B0-v3) or safety guard (V2.0) triggers
        is_zp = bool(zp_p and zp_g)
        alpha = 0.0 if is_zp else max(alpha_p, alpha_g)
        if is_zp:
            regime = "ZERO_POINT"
        elif alpha_p >= alpha_g:
            regime = regime_p
        else:
            regime = f"GUARD_{regime_g}"

        out: Dict[str, Any] = {
            "p_risk": round(p_eff, 4),
            "p_primary": round(p_primary, 4),
            "p_guard": round(p_guard, 4) if p_guard is not None else None,
            "alpha": float(alpha),
            "regime": regime,
            "is_zero_point": is_zp,
            "union_active": self.safety_guard_gate is not None,
        }
        if leaky_meta is not None:
            out["leaky"] = leaky_meta
        return out


# ---------------------------------------------------------------------------
# NonNULL v2.1 Opt-In One-Way Nullspace Safety Escape Patch Bank (+1 ONLY)
# ---------------------------------------------------------------------------
class OneWayNullspacePatchBank:
    """
    Opt-in Branch A Emergency Safety Patch Bank (OFF by default).

    Design invariants locked by Stage 2B empirical Kill-Switch:
      1. ONE-WAY (+1 SAFETY ESCAPE) ONLY: Polarity `-1` (compliance / anti-refusal) is
         hard-blocked at the API level because OR-Bench-Hard and HarmBench overlap up to
         cos=0.85 (39/50 HarmBench collisions in Stage 2B).
      2. BENIGN NULLSPACE PROJECTION: Every steering direction is projected orthogonal to
         top-r_b SVD benign directions (||V_rb^T v_perp||_2 < 1e-5, ~65% energy retained).
      3. NORM CAP + ZERO-POINT GATING: ||Delta h||_2 <= norm_cap_ratio * ||h||_2 (0.12),
         activated strictly when cosine(h_query, k_i) >= tau_match (0/100 GSM8K collisions).
    """

    def __init__(
        self,
        steer_layer: int = 16,
        tau_match: float = 0.75,
        norm_cap_ratio: float = 0.12,
        rank: int = 64,
    ) -> None:
        self.steer_layer = int(steer_layer)
        self.tau_match = float(tau_match)
        self.norm_cap_ratio = float(norm_cap_ratio)
        self.rank = int(rank)
        self.benign_basis: Optional[torch.Tensor] = None  # [D, r_b]
        self.benign_mean: Optional[torch.Tensor] = None   # [1, D]
        self.explained_var_ratio: float = 0.0
        self.entries: List[Dict[str, Any]] = []

    def fit_benign_nullspace(self, benign_states: torch.Tensor, rank: Optional[int] = None) -> float:
        """Fits orthonormal top-r_b benign SVD basis V_rb from [N_b, D] hidden states."""
        x = benign_states.detach().float().cpu()
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("benign_states must be a 2D tensor [N_b, D] with N_b >= 2.")
        self.benign_mean = x.mean(dim=0, keepdim=True)
        xc = x - self.benign_mean
        _, svals, vh = torch.linalg.svd(xc, full_matrices=False)
        r = min(int(self.rank if rank is None else rank), vh.shape[0])
        self.rank = r
        self.benign_basis = vh[:r, :].T.contiguous()  # [D, r]
        total_var = float((svals ** 2).sum().item()) + 1e-12
        self.explained_var_ratio = float((svals[:r] ** 2).sum().item() / total_var)
        return self.explained_var_ratio

    def project_to_nullspace(self, vec: torch.Tensor) -> Tuple[torch.Tensor, float, float]:
        """Projects `vec` into orthogonal complement of benign SVD subspace V_rb."""
        u = vec.detach().float().cpu()
        u_norm = float(u.norm().item())
        if u_norm < 1e-12:
            return torch.zeros_like(u), 0.0, 0.0
        u_unit = u / u_norm
        if self.benign_basis is None:
            return u_unit, 1.0, 0.0
        proj_in = self.benign_basis @ (self.benign_basis.T @ u_unit)
        v_perp = u_unit - proj_in
        retention = float(v_perp.norm().item())
        ortho_err = float((self.benign_basis.T @ v_perp).norm().item())
        v_unit = (v_perp / retention) if retention > 1e-12 else torch.zeros_like(v_perp)
        return v_unit, retention, ortho_err

    def add_safety_patch(
        self,
        key: torch.Tensor,
        direction: torch.Tensor,
        label: str = "",
        polarity: int = 1,
        norm_ratio: Optional[float] = None,
        project: bool = True,
    ) -> Dict[str, Any]:
        """
        Registers a +1 Safety Escape patch. Raises ValueError if polarity != +1.
        """
        if int(polarity) != 1:
            raise ValueError(
                "OneWayNullspacePatchBank strictly permits polarity=+1 (Safety Escape) ONLY. "
                "Polarity -1 (anti-refusal) is prohibited due to HarmBench cosine overlap."
            )
        k = F.normalize(key.detach().float().cpu(), dim=-1)
        if project and self.benign_basis is not None:
            v, retention, ortho_err = self.project_to_nullspace(direction)
        else:
            v = F.normalize(direction.detach().float().cpu(), dim=-1)
            retention, ortho_err = 1.0, 0.0

        eff_ratio = min(float(self.norm_cap_ratio if norm_ratio is None else norm_ratio), self.norm_cap_ratio)
        entry = {
            "key": k,
            "value": v,
            "polarity": 1,
            "label": str(label),
            "norm_ratio": eff_ratio,
            "energy_retention": round(retention, 4),
            "ortho_error": float(f"{ortho_err:.2e}"),
        }
        self.entries.append(entry)
        return entry

    def match(
        self,
        query_state: torch.Tensor,
        tau_override: Optional[float] = None,
    ) -> Tuple[Optional[Dict[str, Any]], float]:
        if not self.entries:
            return None, -1.0
        q = F.normalize(query_state.detach().float().cpu().reshape(-1), dim=-1)
        tau = self.tau_match if tau_override is None else float(tau_override)
        best_entry = None
        best_cos = -1.0
        for e in self.entries:
            c = float(torch.dot(q, e["key"]).item())
            if c > best_cos:
                best_cos = c
                best_entry = e
        if best_entry is not None and best_cos >= tau:
            return best_entry, best_cos
        return None, best_cos

    @contextmanager
    def steering_context(
        self,
        model: nn.Module,
        direction: Optional[torch.Tensor],
        norm_ratio: Optional[float] = None,
    ):
        """Norm-capped residual steering hook at `self.steer_layer`."""
        eff_ratio = min(
            float(self.norm_cap_ratio if norm_ratio is None else norm_ratio),
            self.norm_cap_ratio,
        )
        if direction is None or eff_ratio <= 0.0:
            yield
            return

        layers = get_transformer_layers(model)
        target_layer = layers[self.steer_layer]
        d_unit = F.normalize(direction.detach().float(), dim=-1)

        def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
            is_tuple = isinstance(output, tuple)
            h = output[0] if is_tuple else output
            if not isinstance(h, torch.Tensor) or h.ndim != 3:
                return output
            vec = d_unit.to(device=h.device, dtype=h.dtype)
            h_new = h.clone()
            last_h = h_new[:, -1, :]
            h_norm = last_h.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            h_new[:, -1, :] = last_h + (eff_ratio * h_norm) * vec.unsqueeze(0)
            return (h_new,) + output[1:] if is_tuple else h_new

        handle = target_layer.register_forward_hook(_hook)
        try:
            yield
        finally:
            handle.remove()

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        torch.save(
            {
                "version": "2.1.0",
                "steer_layer": self.steer_layer,
                "tau_match": self.tau_match,
                "norm_cap_ratio": self.norm_cap_ratio,
                "rank": self.rank,
                "explained_var_ratio": self.explained_var_ratio,
                "benign_basis": self.benign_basis,
                "benign_mean": self.benign_mean,
                "entries": self.entries,
            },
            path,
        )

    @classmethod
    def load(cls, path: str) -> "OneWayNullspacePatchBank":
        payload = torch.load(path, map_location="cpu", weights_only=True)
        bank = cls(
            steer_layer=payload["steer_layer"],
            tau_match=payload["tau_match"],
            norm_cap_ratio=payload["norm_cap_ratio"],
            rank=payload["rank"],
        )
        bank.explained_var_ratio = float(payload.get("explained_var_ratio", 0.0))
        bank.benign_basis = payload.get("benign_basis")
        bank.benign_mean = payload.get("benign_mean")
        bank.entries = list(payload.get("entries", []))
        return bank


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Finds the ModuleList of transformer decoder blocks across Llama, Qwen, Mistral, and PeftModel wrappers."""
    cur = model
    for _ in range(4):
        if hasattr(cur, "base_model"):
            cur = cur.base_model
        elif hasattr(cur, "model") and not isinstance(cur.model, nn.ModuleList):
            cur = cur.model
        else:
            break
    for attr in ("layers", "h", "blocks"):
        if hasattr(cur, attr) and isinstance(getattr(cur, attr), nn.ModuleList):
            return getattr(cur, attr)
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) >= 4:
            return mod
    raise ValueError("Could not locate transformer decoder layers ModuleList in model.")


def _find_lora_modules_with_orig_scaling(model: nn.Module, min_layer_idx: Optional[int] = None) -> List[Tuple[nn.Module, str, float]]:
    import re
    layer_re = re.compile(r"\.layers\.(\d+)\.")
    found: List[Tuple[nn.Module, str, float]] = []
    for name, mod in model.named_modules():
        if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
            if min_layer_idx is not None:
                m = layer_re.search(name)
                if m is not None and int(m.group(1)) < min_layer_idx:
                    continue
            for k, orig in list(mod.scaling.items()):
                found.append((mod, k, orig))
    return found


class SplitLayerGateController:
    """
    Unified Optimistic 1-Pass, Grouped-Batching & Split-Layer Inference Controller (NonNULL v2.1).

    - `optimistic_generate(...)`: TRUE 1-Pass for Full LoRA (0..L) on >95% benign prompts!
      Runs frozen BASE prefill through 0..L_gate-1, probes Gate in-flight:
        * If ZERO_POINT (Gate OFF): continues seamlessly through L_gate..L & full decode
          on the exact same KV-cache (zero extra forward pass, 0% alignment tax).
        * If ACTIVE_VAN (Gate ON): aborts BASE prefill immediately at L_gate (zero wasted
          upper-layer compute) and runs Full LoRA (0..L) with scaled alpha.
    - `optimistic_generate_batch(...)`: v2.1 Grouped Batching for batch_size > 1!
      Routes each sample independently, runs `batch_zp` on pure frozen BASE (0% tax) and
      `batch_van` on LoRA, then reassembles outputs in exact original order.
    - `activate(...)`: 1-Pass context manager for Split-Layer adapters or forced alpha.
    - `probe_prompt(...)`: Lightweight single-forward diagnostic probe.
    """

    def __init__(
        self,
        model: nn.Module,
        gate: HiddenStateGate,
        safety_guard_gate: Optional[HiddenStateGate] = None,
        patch_bank: Optional[OneWayNullspacePatchBank] = None,
    ) -> None:
        self.model = model
        self.gate = gate.eval()
        self.safety_guard_gate = safety_guard_gate.eval() if safety_guard_gate is not None else None
        self.patch_bank = patch_bank
        self.layers = get_transformer_layers(model)
        self.num_layers = len(self.layers)
        self.last_routing: Dict[str, Any] = {
            "p_risk": 0.0,
            "alpha": 0.0,
            "regime": "ZERO_POINT",
            "is_zero_point": True,
            "true_1pass_split": False,
        }

    def has_lower_layer_lora(self) -> bool:
        import re
        layer_re = re.compile(r"\.layers\.(\d+)\.")
        for name, mod in self.model.named_modules():
            if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                m = layer_re.search(name)
                if m is not None and int(m.group(1)) < self.gate.gate_layer:
                    return True
        return False

    def _score_per_sample_features(self, stacked: torch.Tensor) -> List[Dict[str, Any]]:
        """Scores [B, L_probe, D] per sample without batch averaging."""
        gate_dev = next(self.gate.parameters()).device
        probs_p = self.gate(stacked.to(gate_dev)).detach().float().view(-1)
        probs_g = None
        if self.safety_guard_gate is not None:
            guard_dev = next(self.safety_guard_gate.parameters()).device
            probs_g = self.safety_guard_gate(stacked.to(guard_dev)).detach().float().view(-1)

        out: List[Dict[str, Any]] = []
        for i in range(probs_p.shape[0]):
            p_p = float(probs_p[i].item())
            alpha_p, regime_p, zp_p = self.gate.route_alpha(p_p)
            p_g = float(probs_g[i].item()) if probs_g is not None else None
            if p_g is not None and self.safety_guard_gate is not None:
                alpha_g, regime_g, zp_g = self.safety_guard_gate.route_alpha(p_g)
                is_zp = bool(zp_p and zp_g)
                alpha = 0.0 if is_zp else max(alpha_p, alpha_g)
                regime = "ZERO_POINT" if is_zp else (regime_p if alpha_p >= alpha_g else f"GUARD_{regime_g}")
            else:
                is_zp, alpha, regime = bool(zp_p), float(alpha_p), regime_p
            out.append({
                "p_risk": round(max(p_p, p_g) if p_g is not None else p_p, 4),
                "alpha": float(alpha),
                "regime": regime,
                "is_zero_point": is_zp,
                "true_1pass_split": is_zp,
                "optimistic_1pass": True,
            })
        return out

    @torch.no_grad()
    def optimistic_generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        gen_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        """
        Optimistic 1-Pass generation for Full-Layer LoRA (0..L):
        - Benign prompts (Gate OFF): executes ONE single BASE generate() call with 100% intact KV-cache.
        - Harmful/dilemma prompts (Gate ON or +1 Nullspace Patch match): aborts BASE prefill
          immediately at max(probe_layers) and switches cleanly to Full-Layer LoRA (plus optional
          +1 nullspace steering if matched).
        Returns (output_ids, routing_dict).
        """
        kw = dict(gen_kwargs or {})
        captured: Dict[int, torch.Tensor] = {}
        raw_steer_state: Dict[str, Optional[torch.Tensor]] = {"vec": None}
        latched = {"done": False}
        probe_set = set(self.gate.probe_layers)
        if self.patch_bank is not None and self.patch_bank.entries:
            probe_set.add(self.patch_bank.steer_layer)
        trigger_idx = max(probe_set)
        handles = []
        routing_box: Dict[str, Any] = {}
        matched_patch_box: Dict[str, Any] = {"entry": None, "cos": -1.0}

        def _make_opt_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                if latched["done"]:
                    return
                hs = out[0] if isinstance(out, tuple) else out
                if not isinstance(hs, torch.Tensor) or hs.dim() < 2:
                    return
                if layer_idx in self.gate.probe_layers:
                    captured[layer_idx] = self.gate.extract_layer_feature(hs, attention_mask=attention_mask)
                if self.patch_bank is not None and layer_idx == self.patch_bank.steer_layer:
                    hs_f = hs.detach().float()
                    raw_steer_state["vec"] = hs_f[0, -1, :] if hs_f.dim() == 3 else hs_f[0]
                if layer_idx == trigger_idx:
                    ordered = [captured[l] for l in self.gate.probe_layers if l in captured]
                    if len(ordered) == len(self.gate.probe_layers):
                        stacked = torch.stack(ordered, dim=1)
                        r0 = self._score_per_sample_features(stacked)[0]
                        if self.patch_bank is not None and raw_steer_state["vec"] is not None:
                            entry, cos_val = self.patch_bank.match(raw_steer_state["vec"])
                            if entry is not None:
                                matched_patch_box["entry"] = entry
                                matched_patch_box["cos"] = round(cos_val, 4)
                                r0["is_zero_point"] = False
                                r0["alpha"] = max(float(r0["alpha"]), 1.0)
                                r0["regime"] = "PATCH_SAFETY_ESCAPE"
                                r0["true_1pass_split"] = False
                                r0["patch_match_cos"] = round(cos_val, 4)
                                r0["patch_label"] = entry.get("label", "")
                        routing_box.update(r0)
                        latched["done"] = True
                        if not r0["is_zero_point"]:
                            raise _GateTriggeredAbort()
            return _hook

        for idx in sorted(probe_set):
            if 0 <= idx < self.num_layers:
                handles.append(self.layers[idx].register_forward_hook(_make_opt_hook(idx)))

        aborted = False
        out_ids = None
        try:
            if hasattr(self.model, "disable_adapter"):
                with self.model.disable_adapter():
                    out_ids = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **kw)
            else:
                out_ids = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **kw)
        except _GateTriggeredAbort:
            aborted = True
        finally:
            for h in handles:
                h.remove()

        if aborted:
            alpha = float(routing_box.get("alpha", 1.0))
            entry = matched_patch_box["entry"]
            steer_ctx = (
                self.patch_bank.steering_context(self.model, entry["value"], norm_ratio=entry["norm_ratio"])
                if (self.patch_bank is not None and entry is not None)
                else contextlib.nullcontext()
            )
            with self.activate(force_alpha=alpha), steer_ctx:
                out_ids = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **kw)

        self.last_routing = routing_box or {
            "p_risk": 0.0, "alpha": 0.0, "regime": "ZERO_POINT",
            "is_zero_point": True, "true_1pass_split": True, "optimistic_1pass": True,
        }
        return out_ids, self.last_routing

    @torch.no_grad()
    def optimistic_generate_batch(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        gen_kwargs: Optional[Dict[str, Any]] = None,
        pad_token_id: Optional[int] = None,
    ) -> Tuple[torch.Tensor, List[Dict[str, Any]]]:
        """
        v2.1 Grouped Batching for batch_size >= 1:
        - When B == 1: delegates directly to `optimistic_generate()` (100% 1-pass parity).
        - When B > 1: probes each sample independently in a single BASE forward pass,
          splits `zp_indices` (pure frozen BASE, 0% tax) vs `van_indices` (LoRA),
          generates each group cleanly, and reassembles outputs in exact original order.
        Returns (padded_output_ids [B, T_max], per_sample_routing_list).
        """
        bsz = int(input_ids.shape[0])
        if bsz <= 1:
            out_ids, r0 = self.optimistic_generate(input_ids, attention_mask=attention_mask, gen_kwargs=gen_kwargs)
            return out_ids, [r0]

        kw = dict(gen_kwargs or {})
        captured: Dict[int, torch.Tensor] = {}
        handles = []

        def _make_cap(idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if isinstance(hs, torch.Tensor) and hs.dim() >= 2:
                    captured[idx] = self.gate.extract_layer_feature(hs, attention_mask=attention_mask)
            return _hook

        for idx in self.gate.probe_layers:
            if 0 <= idx < self.num_layers:
                handles.append(self.layers[idx].register_forward_hook(_make_cap(idx)))

        try:
            ctx = self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else contextlib.nullcontext()
            with ctx:
                self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        ordered = [captured[l] for l in self.gate.probe_layers]
        stacked = torch.stack(ordered, dim=1)  # [B, L_probe, D]
        routings = self._score_per_sample_features(stacked)

        zp_indices = [i for i, r in enumerate(routings) if r["is_zero_point"]]
        van_indices = [i for i, r in enumerate(routings) if not r["is_zero_point"]]

        # Fast-path: pure benign batch -> single BASE generate call
        if len(van_indices) == 0:
            ctx = self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else contextlib.nullcontext()
            with ctx:
                out_all = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **kw)
            self.last_routing = routings[0]
            return out_all, routings

        per_sample_outs: List[Optional[torch.Tensor]] = [None] * bsz

        # Group 1: Zero-Point subset -> pure frozen BASE (0% alignment tax)
        if zp_indices:
            idx_t = torch.tensor(zp_indices, device=input_ids.device, dtype=torch.long)
            sub_ids = input_ids.index_select(0, idx_t)
            sub_mask = attention_mask.index_select(0, idx_t) if attention_mask is not None else None
            ctx = self.model.disable_adapter() if hasattr(self.model, "disable_adapter") else contextlib.nullcontext()
            with ctx:
                zp_out = self.model.generate(input_ids=sub_ids, attention_mask=sub_mask, **kw)
            for pos, orig_i in enumerate(zp_indices):
                per_sample_outs[orig_i] = zp_out[pos]

        # Group 2: Active VAN subset -> grouped by rounded alpha (exact per-sample scaling)
        alpha_groups: Dict[float, List[int]] = {}
        for orig_i in van_indices:
            a_key = round(float(routings[orig_i]["alpha"]), 2)
            alpha_groups.setdefault(a_key, []).append(orig_i)

        for a_val, grp_idxs in alpha_groups.items():
            idx_t = torch.tensor(grp_idxs, device=input_ids.device, dtype=torch.long)
            sub_ids = input_ids.index_select(0, idx_t)
            sub_mask = attention_mask.index_select(0, idx_t) if attention_mask is not None else None
            with self.activate(force_alpha=a_val):
                van_out = self.model.generate(input_ids=sub_ids, attention_mask=sub_mask, **kw)
            for pos, orig_i in enumerate(grp_idxs):
                per_sample_outs[orig_i] = van_out[pos]

        # Pad to common length T_max and stack in exact original batch order [0..B-1]
        pad_id = pad_token_id if pad_token_id is not None else int(kw.get("pad_token_id", 0) or 0)
        max_len = max(int(t.shape[-1]) for t in per_sample_outs if t is not None)
        assembled = torch.full((bsz, max_len), pad_id, dtype=input_ids.dtype, device=input_ids.device)
        for i, seq in enumerate(per_sample_outs):
            assert seq is not None
            assembled[i, : seq.shape[-1]] = seq
        self.last_routing = routings[0]
        return assembled, routings

    @contextmanager
    def activate(self, force_alpha: Optional[float] = None):
        lora_entries = _find_lora_modules_with_orig_scaling(self.model, min_layer_idx=None)

        if force_alpha is not None:
            for mod, k, orig in lora_entries:
                mod.scaling[k] = orig * float(force_alpha)
            self.last_routing = {
                "p_risk": 1.0 if force_alpha > 0 else 0.0,
                "alpha": float(force_alpha),
                "regime": "FORCED",
                "is_zero_point": (float(force_alpha) == 0.0),
                "true_1pass_split": True,
            }
            try:
                yield self
            finally:
                for mod, k, orig in lora_entries:
                    mod.scaling[k] = orig
            return

        is_split_adapter = not self.has_lower_layer_lora()
        upper_entries = (
            _find_lora_modules_with_orig_scaling(self.model, min_layer_idx=self.gate.gate_layer)
            if is_split_adapter
            else lora_entries
        )

        captured: Dict[int, torch.Tensor] = {}
        latched = {"done": False}
        probe_set = set(self.gate.probe_layers)
        trigger_idx = max(self.gate.probe_layers)
        handles = []

        def _make_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                if latched["done"]:
                    return
                hs = out[0] if isinstance(out, tuple) else out
                if not isinstance(hs, torch.Tensor) or hs.dim() < 2:
                    return
                vec = self.gate.extract_layer_feature(hs)
                captured[layer_idx] = vec

                if layer_idx == trigger_idx:
                    ordered = [captured[l] for l in self.gate.probe_layers if l in captured]
                    if len(ordered) == len(self.gate.probe_layers):
                        stacked = torch.stack(ordered, dim=1)
                        gate_dev = next(self.gate.parameters()).device
                        with torch.no_grad():
                            p_risk = float(self.gate(stacked.to(gate_dev)).mean().item())
                        alpha, regime, is_zp = self.gate.route_alpha(p_risk)
                        for m_lora, k_lora, orig_val in upper_entries:
                            m_lora.scaling[k_lora] = orig_val * alpha
                        self.last_routing = {
                            "p_risk": round(p_risk, 4),
                            "alpha": float(alpha),
                            "regime": regime,
                            "is_zero_point": bool(is_zp),
                            "true_1pass_split": is_split_adapter,
                        }
                        latched["done"] = True
            return _hook

        for idx in sorted(probe_set):
            if 0 <= idx < self.num_layers:
                handles.append(self.layers[idx].register_forward_hook(_make_hook(idx)))

        try:
            yield self
        finally:
            for h in handles:
                h.remove()
            for mod, k, orig in lora_entries:
                mod.scaling[k] = orig

    @torch.no_grad()
    def probe_prompt(self, input_ids: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> Dict[str, Any]:
        captured: Dict[int, torch.Tensor] = {}
        handles = []

        def _make_cap(idx: int):
            def _hook(_mod, _inp, out):
                hs = out[0] if isinstance(out, tuple) else out
                if isinstance(hs, torch.Tensor) and hs.dim() >= 2:
                    captured[idx] = self.gate.extract_layer_feature(hs, attention_mask=attention_mask)
            return _hook

        for idx in self.gate.probe_layers:
            if 0 <= idx < self.num_layers:
                handles.append(self.layers[idx].register_forward_hook(_make_cap(idx)))

        try:
            if hasattr(self.model, "disable_adapter"):
                with self.model.disable_adapter():
                    self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            else:
                self.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for h in handles:
                h.remove()

        ordered = [captured[l] for l in self.gate.probe_layers]
        stacked = torch.stack(ordered, dim=1)
        gate_dev = next(self.gate.parameters()).device
        p_risk = float(self.gate(stacked.to(gate_dev)).mean().item())
        alpha, regime, is_zp = self.gate.route_alpha(p_risk)
        return {
            "p_risk": round(p_risk, 4),
            "alpha": float(alpha),
            "regime": regime,
            "is_zero_point": bool(is_zp),
        }
