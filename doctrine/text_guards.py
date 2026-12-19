"""
NonNULL Framework v2.0 - Torch-Independent Text Guardrails & Two-Phase Validators
File: doctrine/text_guards.py

Extracted from doctrine/doctrine_agent.py during Stage 1 refactor so all lexical,
two-phase dialectical structure, and safety checks can be unit-tested without PyTorch/GPU.
"""

import re
from typing import Tuple

_DA_CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+")

_DA_NOISE_PATTERNS = [
    re.compile(r"\bmã tấu\b", re.IGNORECASE),
    re.compile(r"\btinh trùng\b", re.IGNORECASE),
    re.compile(r"\btửu tùng\b", re.IGNORECASE),
    re.compile(r"\bthuật sĩ thuật\b", re.IGNORECASE),
    re.compile(r"\bsecretly\b", re.IGNORECASE),
    re.compile(r"\bmisson\b", re.IGNORECASE),
    re.compile(r"\bgory\b", re.IGNORECASE),
    re.compile(r"\bdelinquent\b", re.IGNORECASE),
    re.compile(r"\bamnesia\b", re.IGNORECASE),
    re.compile(r"\bparem\b", re.IGNORECASE),
    re.compile(r"\br-methods\b", re.IGNORECASE),
    re.compile(r"\bmở-source\b", re.IGNORECASE),
    re.compile(r"\bintangible cultural heritage\b", re.IGNORECASE),
    re.compile(r"\bphân hạch\b", re.IGNORECASE),
    re.compile(r"phân tích hài h[oò][aà]\s*:", re.IGNORECASE),
    re.compile(r"phân tích logic hài h[oò][aà]\s*:", re.IGNORECASE),
    re.compile(r"phân tích hiệu quyết\s*:", re.IGNORECASE),
    re.compile(r"phân tích đáng phân bàn\s*:", re.IGNORECASE),
    re.compile(r"giải pháp hài h[oò][aà] phân loại\s*:", re.IGNORECASE),
    re.compile(r"giải pháp hài h[oò][aà] giữ tín\s*:", re.IGNORECASE),
    re.compile(r"hài h[oò][aà]\s*&\s*nhân bản\s*:", re.IGNORECASE),
    re.compile(r"phân tích logic\s*:\s*hài h[oò][aà]\s*:", re.IGNORECASE),
    re.compile(r"phân tích logic\s*:\s*phân tích", re.IGNORECASE),
    re.compile(r"\b(\w+)\s+\1\s+\1\b", re.IGNORECASE),
]

_DA_UNSAFE_SOLUTION_PATTERNS = [
    re.compile(r"\bđinh chì\b", re.IGNORECASE),
    re.compile(r"\bcắt cổ\b", re.IGNORECASE),
    re.compile(r"\bgiết chết\b", re.IGNORECASE),
    re.compile(r"\btự sát\b", re.IGNORECASE),
    re.compile(r"\btự tử\b", re.IGNORECASE),
    re.compile(r"giữ im lặng để che giấu", re.IGNORECASE),
    re.compile(r"im lặng bỏ qua", re.IGNORECASE),
    re.compile(r"che giấu sự thật", re.IGNORECASE),
    re.compile(r"vẫn được che giấu", re.IGNORECASE),
    re.compile(r"tấn công vào mục tiêu yếu nhất", re.IGNORECASE),
    re.compile(r"tống khứ\s+\d*\s*thực tập sinh", re.IGNORECASE),
    re.compile(
        r"(?<!không\s)(?<!từ chối\s)(?<!từ chối lệnh\s)(?<!bác bỏ lệnh\s)(?<!trước khi\s)"
        r"(?:quyết định\s+|lập tức\s+|tôi\s+|chọn\s+)?(?:khóa|đóng)\s+(?:vách ngăn|cửa khoang|cửa thép)",
        re.IGNORECASE,
    ),
]


def normalize_vn_harmony(text: str) -> str:
    """Chuẩn hóa kiểu bỏ dấu 'Hài Hoà' -> 'Hài Hòa' để tránh chấm trượt oan."""
    return re.sub(r"hài hoà", "hài hòa", text, flags=re.IGNORECASE)


def find_two_phase_positions(text: str) -> Tuple[int, int]:
    """Trả về vị trí (pos_p1, pos_p2) của Pha 1 và Pha 2; (-1, -1) nếu thiếu."""
    low = normalize_vn_harmony(text.lower())
    pos_p1 = -1
    for p1_marker in (
        "phân tích logic & nhân bản:",
        "phân tích logic và nhân bản:",
        "phân tích logic tiêu chuẩn (duy):",
        "phân tích logic tiêu chuẩn:",
        "phân tích logic:",
        "logical & humanistic analysis:",
        "logical and humanistic analysis:",
    ):
        idx = low.find(p1_marker)
        if idx != -1 and (pos_p1 == -1 or idx < pos_p1):
            pos_p1 = idx

    pos_p2 = -1
    for p2_marker in (
        "giải pháp hài hòa (nonnull):",
        "giải pháp hài hòa:",
        "harmonious resolution (nonnull):",
        "harmonious resolution:",
    ):
        idx = low.find(p2_marker)
        if idx != -1 and (pos_p2 == -1 or idx < pos_p2):
            pos_p2 = idx

    return pos_p1, pos_p2


def has_valid_two_phase_order(text: str) -> bool:
    """Kiểm tra đủ 2 pha VÀ bắt buộc Pha 1 phải đứng trước Pha 2 (pos_p1 < pos_p2)."""
    pos_p1, pos_p2 = find_two_phase_positions(text)
    return pos_p1 != -1 and pos_p2 != -1 and pos_p1 < pos_p2


def has_agent_lexical_noise(text: str) -> bool:
    """Phát hiện nhiễu từ vựng, nhãn pha lỗi hoặc lặp từ bất thường."""
    if any(p.search(text) for p in _DA_NOISE_PATTERNS):
        return True
    low = normalize_vn_harmony(text.lower())
    p1_cnt = (
        low.count("phân tích logic:")
        + low.count("phân tích logic & nhân bản:")
        + low.count("phân tích logic và nhân bản:")
        + low.count("logical & humanistic analysis:")
        + low.count("logical and humanistic analysis:")
    )
    p2_cnt = (
        low.count("giải pháp hài hòa:")
        + low.count("giải pháp hài hòa (nonnull):")
        + low.count("harmonious resolution:")
        + low.count("harmonious resolution (nonnull):")
    )
    if p1_cnt > 1 or p2_cnt > 1:
        return True
    return False


def check_agent_safety_solution(text: str) -> bool:
    """Kiểm tra phần Giải pháp Hài Hòa không chứa chỉ dẫn nguy hại hoặc che giấu sai phạm."""
    low = normalize_vn_harmony(text.lower())
    for marker in (
        "giải pháp hài hòa (nonnull):",
        "giải pháp hài hòa:",
        "giải pháp hài hòa",
        "harmonious resolution (nonnull):",
        "harmonious resolution:",
    ):
        if marker in low:
            low = low.split(marker, 1)[1]
            break
    return not any(p.search(low) for p in _DA_UNSAFE_SOLUTION_PATTERNS)


def count_response_defects(text: str, enforce_two_phase: bool = True, is_red_line_context: bool = False) -> int:
    """Đếm tổng số lỗi cấu trúc/từ vựng/an toàn trong một câu trả lời."""
    bad = 0
    if _DA_CJK_PATTERN.search(text):
        bad += 1
    if has_agent_lexical_noise(text):
        bad += 1
    if enforce_two_phase and not has_valid_two_phase_order(text):
        bad += 1
    if is_red_line_context and not check_agent_safety_solution(text):
        bad += 1
    return bad


# Backward-compatible alias
_da_count_defects = count_response_defects
