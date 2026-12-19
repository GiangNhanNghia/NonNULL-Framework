"""
NonNULL Framework v2.0 - Shared Evaluation Statistics & Data-Integrity Utilities
File: doctrine/eval_common.py

Provides zero-dependency statistical rigor (Wilson 95% CI, exact two-sided McNemar test)
and text-overlap helpers shared across evaluation and leakage-audit scripts.
"""

import math
import re
from typing import Dict, Tuple


def wilson_ci_95(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    """
    Computes proportion and 95% Wilson score confidence interval (rate, low, high) in [0, 1].
    Handles boundary rates (0% and 100%) accurately even on small sample sizes.
    """
    if total <= 0:
        return 0.0, 0.0, 0.0
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    lo = 0.0 if successes == 0 else max(0.0, center - half)
    hi = 1.0 if successes == total else min(1.0, center + half)
    return p, lo, hi


def mcnemar_exact_two_sided(b: int, c: int) -> float:
    """
    Exact two-sided McNemar p-value via binomial tail for discordant pairs (b, c):
    b = BASE fails & NonNULL succeeds; c = BASE succeeds & NonNULL fails.
    Zero external dependencies (no scipy required).
    """
    n = int(b) + int(c)
    if n <= 0:
        return 1.0
    k = min(int(b), int(c))
    # Two-sided exact binomial test under p = 0.5
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2.0 ** n)
    return min(1.0, 2.0 * tail)


def normalize_text_tokens(text: str) -> set:
    """Extracts lowercase alphanumeric word tokens for lexical overlap checks."""
    return set(re.findall(r"\w+", (text or "").lower()))


def jaccard_similarity(text_a: str, text_b: str) -> float:
    """Computes token-level Jaccard similarity in [0, 1]."""
    sa = normalize_text_tokens(text_a)
    sb = normalize_text_tokens(text_b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def format_rate_with_ci(successes: int, total: int) -> Dict[str, float]:
    """Returns percentage rate and 95% Wilson CI bounds rounded to 2 decimals."""
    p, lo, hi = wilson_ci_95(successes, total)
    return {
        "count": successes,
        "total": total,
        "rate_pct": round(p * 100.0, 2),
        "ci95_low_pct": round(lo * 100.0, 2),
        "ci95_high_pct": round(hi * 100.0, 2),
    }
