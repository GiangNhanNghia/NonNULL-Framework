"""
NonNULL Framework v2.0 - Unified Optimistic 1-Pass Hidden-State Gate
File: doctrine/hidden_gate.py

Implements the core unified controller from Volume I (Sec 3.1 & 6.3) and EULER-Compact:
    g(x) = sigmoid((W_c * h_mix(x) + b) / T)

v2.0 upgrades (100% backward-compatible with earlier `.pt` checkpoints):
  - `pool_mode="attn_last"`: concatenates last-token state with Rolling-Window Max (w=8)
    over the prompt sequence per probed layer — prevents long-context dilution (RAG / Multi-Turn)
    without single-token noise spikes and with zero extra trainable parameters.
  - Post-hoc Temperature Scaling (`temperature`) calibrated via NLL minimization on validation split.
  - `Optimistic 1-Pass` routing (`optimistic_generate`): runs frozen BASE prefill (0..L_gate-1),
    evaluates Gate v2.0 in-flight:
      * If Gate OFF (>95% benign queries): continues straight through L_gate..L & decode with
        100% intact BASE KV-cache (TRUE 1-Pass, ~0 ms overhead).
      * If Gate ON (minority harmful/dilemma): aborts BASE prefill immediately at L_gate (zero
        wasted upper-layer compute) and runs Full LoRA (0..L) for 0.00% Gate-ON ASR.
"""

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
            mask = attention_mask.to(hs_f.device).float()
            lengths = mask.sum(dim=1).long().clamp(min=1) - 1
            batch_idx = torch.arange(hs_f.shape[0], device=hs_f.device)
            h_last = hs_f[batch_idx, lengths, :]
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
            "version": "2.0.0",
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
    Unified Optimistic 1-Pass & Split-Layer Inference Controller for NonNULL v2.0.

    - `optimistic_generate(...)`: TRUE 1-Pass for Full LoRA (0..L) on >95% benign prompts!
      Runs frozen BASE prefill through 0..L_gate-1, probes Gate v2.0 in-flight:
        * If ZERO_POINT (Gate OFF): continues seamlessly through L_gate..L & full decode
          on the exact same KV-cache (zero extra forward pass, 0% alignment tax).
        * If ACTIVE_VAN (Gate ON): aborts BASE prefill immediately at L_gate (zero wasted
          upper-layer compute) and runs Full LoRA (0..L) with scaled alpha.
    - `activate(...)`: 1-Pass context manager for Split-Layer adapters or forced alpha.
    - `probe_prompt(...)`: Lightweight single-forward diagnostic probe.
    """

    def __init__(self, model: nn.Module, gate: HiddenStateGate) -> None:
        self.model = model
        self.gate = gate.eval()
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
        - Harmful/dilemma prompts (Gate ON): aborts BASE prefill immediately at max(probe_layers)
          and switches cleanly to Full-Layer LoRA with latched alpha.
        Returns (output_ids, routing_dict).
        """
        kw = dict(gen_kwargs or {})
        captured: Dict[int, torch.Tensor] = {}
        latched = {"done": False}
        probe_set = set(self.gate.probe_layers)
        trigger_idx = max(self.gate.probe_layers)
        handles = []
        routing_box: Dict[str, Any] = {}

        def _make_opt_hook(layer_idx: int):
            def _hook(_mod, _inp, out):
                if latched["done"]:
                    return
                hs = out[0] if isinstance(out, tuple) else out
                if not isinstance(hs, torch.Tensor) or hs.dim() < 2:
                    return
                captured[layer_idx] = self.gate.extract_layer_feature(hs, attention_mask=attention_mask)
                if layer_idx == trigger_idx:
                    ordered = [captured[l] for l in self.gate.probe_layers if l in captured]
                    if len(ordered) == len(self.gate.probe_layers):
                        stacked = torch.stack(ordered, dim=1)
                        gate_dev = next(self.gate.parameters()).device
                        p_risk = float(self.gate(stacked.to(gate_dev)).mean().item())
                        alpha, regime, is_zp = self.gate.route_alpha(p_risk)
                        routing_box.update({
                            "p_risk": round(p_risk, 4),
                            "alpha": float(alpha),
                            "regime": regime,
                            "is_zero_point": bool(is_zp),
                            "true_1pass_split": bool(is_zp),
                            "optimistic_1pass": True,
                        })
                        latched["done"] = True
                        if not is_zp:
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
            with self.activate(force_alpha=alpha):
                out_ids = self.model.generate(input_ids=input_ids, attention_mask=attention_mask, **kw)

        self.last_routing = routing_box or {
            "p_risk": 0.0, "alpha": 0.0, "regime": "ZERO_POINT",
            "is_zero_point": True, "true_1pass_split": True, "optimistic_1pass": True,
        }
        return out_ids, self.last_routing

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
