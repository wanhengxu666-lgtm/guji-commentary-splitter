"""Lossless text normalizer, variant mapping, index tracking, and balanced bracket masking."""

from __future__ import annotations

import bisect
from dataclasses import dataclass, field
import json
import logging
from pathlib import Path
from typing import Iterable, Optional, Sequence
import unicodedata

from opencc import OpenCC

from core.provenance import HTML_COMMENT_RE, strip_html_comments

logger = logging.getLogger(__name__)

DEFAULT_BRACKET_PAIRS: tuple[tuple[str, str], ...] = (
    ("（", "）"),
    ("〔", "〕"),
    ("【", "】"),
)


def is_skip_char(ch: str) -> bool:
    """Return True if a character should be skipped in the comparison layer.

    Skips whitespace, full/half-width punctuation, symbols, control/format chars,
    and Markdown heading markers ('#'). Preserves CJK ideographs, letters, and numbers.
    """
    if ch.isspace() or ch == "#":
        return True
    cat = unicodedata.category(ch)
    if not cat:
        return True
    return cat[0] in ("P", "S", "Z", "C")


def count_content_chars(raw_slice: str) -> int:
    """Count non-punctuation, non-whitespace, non-comment content characters in a raw slice."""
    cleaned = strip_html_comments(raw_slice)
    return sum(1 for ch in cleaned if not is_skip_char(ch))


def load_variants_map(path: str | Path) -> dict[str, str]:
    """Load ancient Chinese variant character normalization map from JSON."""
    map_path = Path(path)
    if not map_path.exists():
        logger.warning("异体字映射表不存在，将使用空映射表: %s", map_path)
        return {}
    with map_path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"variants_map.json 必须是 JSON 对象: {map_path}")
    return {str(k): str(v) for k, v in data.items() if k and v}


def _build_skip_ranges(comment_spans: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    if not comment_spans:
        return []
    sorted_spans = sorted(comment_spans)
    merged: list[tuple[int, int]] = [sorted_spans[0]]
    for s, e in sorted_spans[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def _in_ranges(pos: int, ranges: Sequence[tuple[int, int]], starts: Sequence[int]) -> bool:
    if not ranges:
        return False
    idx = bisect.bisect_right(starts, pos) - 1
    if idx >= 0:
        s, e = ranges[idx]
        return s <= pos < e
    return False


def find_balanced_brackets(
    raw_text: str,
    bracket_pairs: Sequence[Sequence[str]] = DEFAULT_BRACKET_PAIRS,
    max_bracket_len: int = 1500,
    comment_spans: Optional[Sequence[tuple[int, int]]] = None,
) -> tuple[list[tuple[int, int]], list[str]]:
    """Scan raw text for well-formed, balanced, non-oversized bracket intervals.

    Anti-book-swallowing protection:
    - Unclosed brackets degrade to plain text with a warning.
    - Cross-nested / mismatched brackets degrade to plain text with a warning.
    - Bracket pairs whose inner length exceeds `max_bracket_len` degrade to plain
      text with a warning.
    Returns (sorted_merged_outermost_spans, warnings).
    """
    open_to_close: dict[str, str] = {}
    close_to_open: dict[str, str] = {}
    for pair in bracket_pairs:
        if len(pair) != 2:
            continue
        op, cl = pair[0], pair[1]
        open_to_close[op] = cl
        close_to_open[cl] = op

    if not open_to_close:
        return [], []

    if comment_spans is None:
        comment_spans = [(m.start(), m.end()) for m in HTML_COMMENT_RE.finditer(raw_text)]
    skip_ranges = _build_skip_ranges(comment_spans)
    skip_starts = [s for s, _ in skip_ranges]

    # Stack items: (open_char, index, corrupted_flag)
    stack: list[list[object]] = []
    valid_spans: list[tuple[int, int]] = []
    warnings: list[str] = []

    for idx, ch in enumerate(raw_text):
        if _in_ranges(idx, skip_ranges, skip_starts):
            continue

        if ch in open_to_close:
            stack.append([ch, idx, False])
        elif ch in close_to_open:
            expected_open = close_to_open[ch]
            if not stack:
                msg = f"位置 {idx} 发现孤立右括号 '{ch}'，已退化为普通文本。"
                warnings.append(msg)
                logger.warning(msg)
                continue

            if stack[-1][0] == expected_open:
                _, open_idx, corrupted = stack.pop()
                assert isinstance(open_idx, int)
                inner_len = idx - open_idx - 1
                if corrupted:
                    msg = (
                        f"位置 {open_idx}-{idx + 1} 括号区间内部存在嵌套错乱，已退化为普通文本。"
                    )
                    warnings.append(msg)
                    logger.warning(msg)
                elif inner_len > max_bracket_len:
                    msg = (
                        f"位置 {open_idx}-{idx + 1} 括号内容长度 {inner_len} 超过上限 "
                        f"{max_bracket_len}，触发防吞书保护，已退化为普通文本。"
                    )
                    warnings.append(msg)
                    logger.warning(msg)
                else:
                    valid_spans.append((open_idx, idx + 1))
            else:
                # Check whether expected_open exists deeper in the stack (broken nesting).
                match_pos = -1
                for k in range(len(stack) - 1, -1, -1):
                    if stack[k][0] == expected_open:
                        match_pos = k
                        break
                if match_pos == -1:
                    msg = f"位置 {idx} 右括号 '{ch}' 无匹配左括号，已退化为普通文本。"
                    warnings.append(msg)
                    logger.warning(msg)
                else:
                    # Unclosed inner brackets exist between match_pos and top: discard both
                    # the corrupted outer pair and unclosed inner brackets.
                    discarded = stack[match_pos:]
                    del stack[match_pos:]
                    outer_open_idx = discarded[0][1]
                    msg = (
                        f"位置 {outer_open_idx}-{idx + 1} 发生括号嵌套错乱（含未闭合内层括号），"
                        "触发防吞书保护，已退化为普通文本。"
                    )
                    warnings.append(msg)
                    logger.warning(msg)
                    # Mark any remaining enclosing parent as corrupted as well.
                    if stack:
                        stack[-1][2] = True

    for open_ch, open_idx, _ in stack:
        msg = (
            f"位置 {open_idx} 左括号 '{open_ch}' 未闭合，触发防吞书保护，已退化为普通文本。"
        )
        warnings.append(msg)
        logger.warning(msg)

    if not valid_spans:
        return [], warnings

    # Keep outermost non-overlapping valid spans (inner valid spans covered by a valid outer
    # span are merged into the outer span).
    valid_spans.sort(key=lambda x: (x[0], -x[1]))
    outermost: list[tuple[int, int]] = []
    for s, e in valid_spans:
        if outermost and s >= outermost[-1][0] and e <= outermost[-1][1]:
            continue
        if outermost and s < outermost[-1][1]:
            # Defensive guard against partial overlap (should not happen with stack matching).
            continue
        outermost.append((s, e))

    return outermost, warnings


@dataclass
class NormalizedText:
    """Lossless normalized view of a raw text with exact back-mapping to raw indices."""

    raw_text: str
    norm_chars: str
    orig_indices: list[int]
    bracket_masks: list[tuple[int, int]] = field(default_factory=list)
    comment_spans: list[tuple[int, int]] = field(default_factory=list)
    bracket_warnings: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.norm_chars)

    def slice_raw(self, norm_start: int, norm_end: int) -> str:
        """Restore exact original text slice for normalized range [norm_start, norm_end)."""
        if norm_start >= norm_end or norm_start < 0 or norm_end > len(self.orig_indices):
            return ""
        raw_start = self.orig_indices[norm_start]
        raw_end = self.orig_indices[norm_end - 1] + 1
        return self.raw_text[raw_start:raw_end]


class TextNormalizer:
    """Lossless comparison-layer normalizer with OpenCC t2s and variant map support."""

    def __init__(
        self,
        t2s_enabled: bool = True,
        variants_map: Optional[dict[str, str]] = None,
        bracket_pairs: Sequence[Sequence[str]] = DEFAULT_BRACKET_PAIRS,
        max_bracket_len: int = 1500,
    ) -> None:
        self.t2s_enabled = t2s_enabled
        self.variants_map: dict[str, str] = dict(variants_map or {})
        self.bracket_pairs = [tuple(p) for p in bracket_pairs if len(p) == 2]
        self.max_bracket_len = max_bracket_len
        self._cc: Optional[OpenCC] = OpenCC("t2s") if t2s_enabled else None
        self._char_cache: dict[str, str] = {}

    def normalize_char(self, ch: str) -> str:
        """Normalize a single character strictly 1-to-1 for the comparison layer."""
        cached = self._char_cache.get(ch)
        if cached is not None:
            return cached

        out = ch
        if self.t2s_enabled and self._cc is not None:
            converted = self._cc.convert(out)
            if converted:
                out = converted[0]
            out = self.variants_map.get(out, out)
            # Also check variant map directly on original char in case t2s left a rare glyph.
            if out == ch and ch in self.variants_map:
                out = self.variants_map[ch]
        else:
            # When t2s is disabled, only apply variant mapping for identical-script variants
            # if configured? Wait: variants_map still normalizes orthographic variants.
            out = self.variants_map.get(out, out)

        self._char_cache[ch] = out
        return out

    def normalize(
        self,
        raw_text: str,
        apply_bracket_mask: bool = False,
        comment_spans: Optional[Iterable[tuple[int, int]]] = None,
    ) -> NormalizedText:
        """Build lossless normalized sequence and original index mapping."""
        if comment_spans is None:
            c_spans = [(m.start(), m.end()) for m in HTML_COMMENT_RE.finditer(raw_text)]
        else:
            c_spans = list(comment_spans)

        bracket_masks: list[tuple[int, int]] = []
        bracket_warnings: list[str] = []
        if apply_bracket_mask:
            bracket_masks, bracket_warnings = find_balanced_brackets(
                raw_text=raw_text,
                bracket_pairs=self.bracket_pairs,
                max_bracket_len=self.max_bracket_len,
                comment_spans=c_spans,
            )

        skip_ranges = _build_skip_ranges(c_spans + bracket_masks)
        skip_starts = [s for s, _ in skip_ranges]

        norm_list: list[str] = []
        orig_indices: list[int] = []

        n = len(raw_text)
        idx = 0
        skip_ptr = 0
        num_skips = len(skip_ranges)

        while idx < n:
            while skip_ptr < num_skips and skip_ranges[skip_ptr][1] <= idx:
                skip_ptr += 1
            if skip_ptr < num_skips and skip_ranges[skip_ptr][0] <= idx < skip_ranges[skip_ptr][1]:
                idx = skip_ranges[skip_ptr][1]
                continue

            ch = raw_text[idx]
            if not is_skip_char(ch):
                norm_list.append(self.normalize_char(ch))
                orig_indices.append(idx)
            idx += 1

        return NormalizedText(
            raw_text=raw_text,
            norm_chars="".join(norm_list),
            orig_indices=orig_indices,
            bracket_masks=bracket_masks,
            comment_spans=c_spans,
            bracket_warnings=bracket_warnings,
        )
