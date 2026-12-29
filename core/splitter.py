"""Two-level deterministic B - A alignment engine, false-anchor filtering, and record classification."""

from __future__ import annotations

import bisect
from collections import Counter
from dataclasses import dataclass
import difflib
import logging
import re
from typing import Any, Optional, Sequence

from core.normalizer import (
    DEFAULT_BRACKET_PAIRS,
    NormalizedText,
    TextNormalizer,
    count_content_chars,
)
from core.provenance import ProvenanceTracker, strip_html_comments

logger = logging.getLogger(__name__)

# Closing / sentence-ending punctuation that naturally attaches to the end of an A anchor.
_TRAILING_ANCHOR_PUNCT = set("。！？，、；：」』》”’.,;:!?")
# Opening punctuation that naturally attaches to the start of an A anchor.
_LEADING_ANCHOR_PUNCT = set("「『《“‘")

_SENTENCE_SPLIT_RE = re.compile(r"[^。！？；]+[。！？；]*")

BOOK_TITLE_RE = re.compile(r"《[^《》\r\n]{1,40}》")
CITE_CUE_RE = re.compile(
    r"(?:謹按|谨按|謹案|谨案|臣按|愚按|按[：:]|案[：:]|"
    r"正義曰|正义曰|正義云|正义云|"
    r"注云|注曰|註云|註曰|疏云|疏曰|"
    r"集解|集注|集註|釋文|释文|音義|音义|"
    r"皇疏|鄭注|郑注|孔曰|馬曰|马曰|包曰|何晏曰|朱子曰)"
)

_BACK_MATTER_HEADING_RE = re.compile(
    r"^\s*[（〔【]?\s*(?:跋|後記|后记|後序|后序|附錄|附录|牌記|牌记|題記|题记|識語|识语)"
)
_TRAILING_COMMENTARY_CUE_RE = re.compile(
    r"^\s*(?:謹按|谨按|謹案|谨案|臣按|愚按|按[：:]|案[：:]|"
    r"正義曰|正义曰|正義云|正义云|"
    r"注云|注曰|註云|註曰|疏云|疏曰|"
    r"集解|集注|集註|釋文|释文|音義|音义|皇疏|鄭注|郑注)"
)


@dataclass(frozen=True)
class MatchBlock:
    """Contiguous aligned character range in normalized A and normalized B."""

    a_start: int
    b_start: int
    length: int

    @property
    def a_end(self) -> int:
        return self.a_start + self.length

    @property
    def b_end(self) -> int:
        return self.b_start + self.length


@dataclass
class SplitResult:
    """Complete output of running the deterministic splitter on A and B."""

    book_name: str
    records: list[dict[str, Any]]
    stats: dict[str, Any]
    bracket_warnings: list[str]
    used_lis: bool
    lis_anchor_count: int


def extract_explicit_refs_regex(text: str) -> list[str]:
    """Extract book titles 《...》 and common exegetical citation lead-ins in order, deduplicated."""
    if not text:
        return []
    matches: list[tuple[int, str]] = []
    for m in BOOK_TITLE_RE.finditer(text):
        matches.append((m.start(), m.group(0)))
    for m in CITE_CUE_RE.finditer(text):
        matches.append((m.start(), m.group(0)))
    matches.sort(key=lambda item: item[0])

    seen: set[str] = set()
    ordered: list[str] = []
    for _, val in matches:
        if val not in seen:
            seen.add(val)
            ordered.append(val)
    return ordered


def extract_anchor_sentence(matched_a_segment: str, max_len: int = 80) -> str:
    """Extract the trailing 1-2 sentences (<= max_len chars) from matched_a_segment."""
    text = matched_a_segment.strip()
    if not text:
        return ""
    if len(text) <= max_len:
        parts = [p.strip() for p in _SENTENCE_SPLIT_RE.findall(text) if p.strip()]
        if len(parts) <= 2:
            return text
        candidate = "".join(parts[-2:])
        if len(candidate) <= max_len:
            return candidate
        return parts[-1][-max_len:]

    parts = [p.strip() for p in _SENTENCE_SPLIT_RE.findall(text) if p.strip()]
    if not parts:
        return text[-max_len:]

    if len(parts) >= 2:
        last_two = "".join(parts[-2:])
        if len(last_two) <= max_len:
            return last_two

    last_one = parts[-1]
    if len(last_one) <= max_len:
        return last_one
    return last_one[-max_len:]


def _sanitize_slug(book_name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", book_name.strip()).strip("_")
    return cleaned or "book"


class _FenwickMax:
    """1-indexed Fenwick tree storing prefix maximum of (score, index)."""

    def __init__(self, size: int) -> None:
        self.size = size
        self.tree: list[tuple[float, int]] = [(0.0, -1)] * (size + 1)

    def update(self, idx: int, val: tuple[float, int]) -> None:
        while idx <= self.size:
            if val[0] > self.tree[idx][0]:
                self.tree[idx] = val
            idx += idx & -idx

    def query(self, idx: int) -> tuple[float, int]:
        best = (0.0, -1)
        while idx > 0:
            if self.tree[idx][0] > best[0]:
                best = self.tree[idx]
            idx -= idx & -idx
        return best


def _collect_ngram_candidates(
    norm_a: str,
    norm_b: str,
    n: int,
    step: int,
    max_b_hits: int,
) -> list[tuple[int, int, int]]:
    """Find (a_pos, b_pos, b_hit_count) candidates for unique A N-grams occurring 1..max_b_hits times in B."""
    len_a = len(norm_a)
    len_b = len(norm_b)
    if len_a < n or len_b < n:
        return []

    # Count all N-grams in A at stride 1 to ensure true global uniqueness in A.
    counts_a: Counter[str] = Counter(norm_a[i : i + n] for i in range(len_a - n + 1))

    # Select unique A N-grams spaced by `step`.
    unique_a: dict[str, int] = {}
    last_taken = -step
    for i in range(len_a - n + 1):
        if i - last_taken < step:
            continue
        gram = norm_a[i : i + n]
        if counts_a[gram] == 1:
            unique_a[gram] = i
            last_taken = i

    if not unique_a:
        return []

    # Scan B once and record up to max_b_hits + 1 positions per unique A N-gram.
    hits_b: dict[str, list[int]] = {}
    for j in range(len_b - n + 1):
        gram = norm_b[j : j + n]
        if gram in unique_a:
            pos_list = hits_b.get(gram)
            if pos_list is None:
                hits_b[gram] = [j]
            elif len(pos_list) <= max_b_hits:
                pos_list.append(j)

    candidates: list[tuple[int, int, int]] = []
    for gram, a_pos in unique_a.items():
        pos_list = hits_b.get(gram)
        if not pos_list or len(pos_list) > max_b_hits:
            continue
        hit_count = len(pos_list)
        for b_pos in pos_list:
            candidates.append((a_pos, b_pos, hit_count))

    candidates.sort(key=lambda item: (item[0], -item[1]))
    return candidates


@dataclass(frozen=True)
class _SuperAnchor:
    """Merged maximal exact match (diagonal super-anchor) for Level 1 LIS chaining."""

    a_start: int
    b_start: int
    length: int
    min_b_hits: int
    occ_rank: int = 0

    @property
    def a_end(self) -> int:
        return self.a_start + self.length

    @property
    def b_end(self) -> int:
        return self.b_start + self.length


def _coalesce_diagonal_candidates(
    norm_a: str,
    norm_b: str,
    candidates: Sequence[tuple[int, int, int]],
    n: int,
) -> list[_SuperAnchor]:
    """Merge adjacent/overlapping N-gram hits on the same diagonal and extend to Maximal Exact Matches (MEMs).

    Prevents LIS from jumping mid-sentence into a commentary quote and eliminates dangling 1-2 char
    sentence-edge fragments left by N-gram stride stepping.
    """
    if not candidates:
        return []

    len_a = len(norm_a)
    len_b = len(norm_b)

    by_diag: dict[int, list[tuple[int, int, int]]] = {}
    for a_pos, b_pos, hit_count in candidates:
        by_diag.setdefault(b_pos - a_pos, []).append((a_pos, b_pos, hit_count))

    # Deduplicate extended MEM intervals keyed by (a_start, b_start, length).
    mem_min_hits: dict[tuple[int, int, int], int] = {}
    for hits in by_diag.values():
        hits.sort(key=lambda item: item[0])
        cur_a, cur_b, cur_min_hits = hits[0]
        cur_end_a = cur_a + n
        segments: list[tuple[int, int, int, int]] = []
        for a_pos, b_pos, hit_count in hits[1:]:
            if a_pos <= cur_end_a:
                cur_end_a = max(cur_end_a, a_pos + n)
                if hit_count < cur_min_hits:
                    cur_min_hits = hit_count
            else:
                segments.append((cur_a, cur_b, cur_end_a - cur_a, cur_min_hits))
                cur_a, cur_b, cur_min_hits = a_pos, b_pos, hit_count
                cur_end_a = a_pos + n
        segments.append((cur_a, cur_b, cur_end_a - cur_a, cur_min_hits))

        for a_s, b_s, seg_len, min_hits in segments:
            a_e = a_s + seg_len
            b_e = b_s + seg_len
            while a_s > 0 and b_s > 0 and norm_a[a_s - 1] == norm_b[b_s - 1]:
                a_s -= 1
                b_s -= 1
            while a_e < len_a and b_e < len_b and norm_a[a_e] == norm_b[b_e]:
                a_e += 1
                b_e += 1
            key = (a_s, b_s, a_e - a_s)
            prev_h = mem_min_hits.get(key)
            if prev_h is None or min_hits < prev_h:
                mem_min_hits[key] = min_hits

    merged_raw = [(a_s, b_s, length, mh) for (a_s, b_s, length), mh in mem_min_hits.items()]

    # Assign earliest-occurrence rank among super-anchors sharing the same A interval.
    by_a_span: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for item in merged_raw:
        by_a_span.setdefault((item[0], item[2]), []).append(item)

    anchors: list[_SuperAnchor] = []
    for group in by_a_span.values():
        group.sort(key=lambda x: x[1])
        for rank, (a_s, b_s, length, min_hits) in enumerate(group):
            anchors.append(
                _SuperAnchor(
                    a_start=a_s,
                    b_start=b_s,
                    length=length,
                    min_b_hits=min_hits,
                    occ_rank=rank,
                )
            )

    anchors.sort(key=lambda x: (x.a_start, x.b_start))
    return anchors


def _compute_local_support(
    anchors: Sequence[_SuperAnchor],
    a_window: int = 250,
    b_slope_cap: int = 20,
    b_slack: int = 500,
) -> list[int]:
    """Compute local monotonic diagonal density support (counting distinct neighbor A-positions)."""
    m = len(anchors)
    support_sets: list[set[int]] = [set() for _ in range(m)]
    if m <= 1:
        return [0] * m

    left = 0
    for i in range(m):
        ai = anchors[i].a_start
        bi = anchors[i].b_start
        while left < i and ai - anchors[left].a_start > a_window:
            left += 1
        for j in range(left, i):
            aj = anchors[j].a_start
            bj = anchors[j].b_start
            da = ai - aj
            if da <= 0:
                continue
            db = bi - bj
            if 0 < db <= da * b_slope_cap + b_slack:
                support_sets[i].add(aj)
                support_sets[j].add(ai)
    return [len(s) for s in support_sets]


def find_lis_global_anchors(
    norm_a: str,
    norm_b: str,
    ngram_size: int = 10,
    ngram_fallback_size: int = 8,
    ngram_step: int = 5,
    max_b_hits: int = 3,
) -> list[MatchBlock]:
    """Level 1: Diagonal-coalesced weighted LIS + local density global strong anchor chain."""
    chosen_n = ngram_size
    candidates = _collect_ngram_candidates(
        norm_a, norm_b, n=ngram_size, step=ngram_step, max_b_hits=max_b_hits
    )
    distinct_a = len({c[0] for c in candidates})
    min_desired = max(3, len(norm_a) // 800)

    if distinct_a < min_desired and ngram_fallback_size < ngram_size:
        fallback_candidates = _collect_ngram_candidates(
            norm_a,
            norm_b,
            n=ngram_fallback_size,
            step=max(1, min(ngram_step, ngram_fallback_size // 2)),
            max_b_hits=max_b_hits,
        )
        if len({c[0] for c in fallback_candidates}) > distinct_a:
            candidates = fallback_candidates
            chosen_n = ngram_fallback_size

    if not candidates:
        return []

    super_anchors = _coalesce_diagonal_candidates(norm_a, norm_b, candidates, n=chosen_n)
    m = len(super_anchors)
    support = _compute_local_support(super_anchors)

    weights: list[float] = []
    for i, anc in enumerate(super_anchors):
        len_factor = anc.length / float(chosen_n)
        base_w = (3.0 if anc.min_b_hits == 1 else 1.5) * len_factor
        density_bonus = min(support[i], 12) * 0.5
        # Tiny tie-breaker favoring earlier B occurrence when diagonal density is identical
        # (e.g. original sentence immediately followed by a commentary quoting the same sentence).
        occ_tiebreak = -1e-4 * anc.occ_rank
        weights.append(base_w + density_bonus + occ_tiebreak)

    # Coordinate-compress b_end values for O(M log M) strictly non-overlapping weighted LIS.
    unique_b_ends = sorted({anc.b_end for anc in super_anchors})
    b_end_to_rank = {b: idx + 1 for idx, b in enumerate(unique_b_ends)}
    fenwick = _FenwickMax(len(unique_b_ends))

    # Pending queue sorted by a_end so an anchor is inserted only once a_prev.a_end <= a_curr.a_start.
    order_by_a_end = sorted(range(m), key=lambda idx: super_anchors[idx].a_end)
    ins_ptr = 0

    dp_score = [0.0] * m
    parent = [-1] * m
    best_total = -1.0
    best_end = -1

    for i in range(m):
        anc = super_anchors[i]
        while ins_ptr < m and super_anchors[order_by_a_end[ins_ptr]].a_end <= anc.a_start:
            prev_i = order_by_a_end[ins_ptr]
            prev_rank = b_end_to_rank[super_anchors[prev_i].b_end]
            fenwick.update(prev_rank, (dp_score[prev_i], prev_i))
            ins_ptr += 1

        query_rank = bisect.bisect_right(unique_b_ends, anc.b_start)
        prev_score, prev_idx = fenwick.query(query_rank) if query_rank > 0 else (0.0, -1)

        dp_score[i] = prev_score + weights[i]
        parent[i] = prev_idx

        if dp_score[i] > best_total:
            best_total = dp_score[i]
            best_end = i

    if best_end == -1:
        return []

    chain_indices: list[int] = []
    cur = best_end
    while cur != -1:
        chain_indices.append(cur)
        cur = parent[cur]
    chain_indices.reverse()

    # Drop isolated boundary multi-hit outliers (e.g. a commentary/preface quote at book edges).
    if len(chain_indices) >= 3:
        first_idx = chain_indices[0]
        if super_anchors[first_idx].min_b_hits > 1 and support[first_idx] == 0:
            chain_indices.pop(0)
        last_idx = chain_indices[-1]
        if (
            len(chain_indices) >= 2
            and super_anchors[last_idx].min_b_hits > 1
            and support[last_idx] == 0
        ):
            chain_indices.pop()

    return [
        MatchBlock(
            a_start=super_anchors[idx].a_start,
            b_start=super_anchors[idx].b_start,
            length=super_anchors[idx].length,
        )
        for idx in chain_indices
    ]


def _merge_contiguous_blocks(blocks: Sequence[MatchBlock]) -> list[MatchBlock]:
    if not blocks:
        return []
    merged: list[MatchBlock] = [blocks[0]]
    for blk in blocks[1:]:
        prev = merged[-1]
        if prev.a_end == blk.a_start and prev.b_end == blk.b_start:
            merged[-1] = MatchBlock(prev.a_start, prev.b_start, prev.length + blk.length)
        else:
            merged.append(blk)
    return merged


def _align_block_pair(
    norm_a: str,
    norm_b: str,
    a_off: int,
    a_end: int,
    b_off: int,
    b_end: int,
) -> list[MatchBlock]:
    if a_off >= a_end or b_off >= b_end:
        return []
    matcher = difflib.SequenceMatcher(
        None, norm_a[a_off:a_end], norm_b[b_off:b_end], autojunk=False
    )
    out: list[MatchBlock] = []
    for match in matcher.get_matching_blocks():
        if match.size > 0:
            out.append(
                MatchBlock(
                    a_start=a_off + match.a,
                    b_start=b_off + match.b,
                    length=match.size,
                )
            )
    return out


def filter_false_anchors(
    blocks: Sequence[MatchBlock],
    len_a: int,
    len_b: int,
    min_anchor_len: int = 3,
) -> list[MatchBlock]:
    """Remove isolated short matches (< min_anchor_len) flanked on BOTH sides by non-empty diff spans."""
    if min_anchor_len <= 1 or not blocks:
        return list(blocks)

    current = list(blocks)
    while True:
        kept: list[MatchBlock] = []
        removed_any = False
        n = len(current)
        for i, blk in enumerate(current):
            if blk.length < min_anchor_len:
                prev_a_end = current[i - 1].a_end if i > 0 else 0
                prev_b_end = current[i - 1].b_end if i > 0 else 0
                next_a_start = current[i + 1].a_start if i + 1 < n else len_a
                next_b_start = current[i + 1].b_start if i + 1 < n else len_b

                left_has_diff = (blk.a_start > prev_a_end) or (blk.b_start > prev_b_end)
                right_has_diff = (next_a_start > blk.a_end) or (next_b_start > blk.b_end)

                if left_has_diff and right_has_diff:
                    removed_any = True
                    continue
            kept.append(blk)

        if not removed_any:
            return kept
        current = kept


def split_blocks_at_bracket_masks(
    blocks: Sequence[MatchBlock],
    norm_b: NormalizedText,
) -> list[MatchBlock]:
    """Split aligned MatchBlocks wherever a masked bracket interval sits between two consecutive B chars."""
    if not blocks or not norm_b.bracket_masks:
        return list(blocks)

    mask_starts = [s for s, _ in norm_b.bracket_masks]
    orig_b = norm_b.orig_indices
    result: list[MatchBlock] = []

    for blk in blocks:
        seg_start_offset = 0
        for k in range(blk.length - 1):
            raw_left = orig_b[blk.b_start + k]
            raw_right = orig_b[blk.b_start + k + 1]
            # Check if any bracket mask starts strictly after raw_left and ends <= raw_right.
            idx = bisect.bisect_right(mask_starts, raw_left)
            if idx < len(norm_b.bracket_masks):
                ms, me = norm_b.bracket_masks[idx]
                if raw_left < ms and me <= raw_right:
                    seg_len = (k + 1) - seg_start_offset
                    result.append(
                        MatchBlock(
                            a_start=blk.a_start + seg_start_offset,
                            b_start=blk.b_start + seg_start_offset,
                            length=seg_len,
                        )
                    )
                    seg_start_offset = k + 1
        rem_len = blk.length - seg_start_offset
        if rem_len > 0:
            result.append(
                MatchBlock(
                    a_start=blk.a_start + seg_start_offset,
                    b_start=blk.b_start + seg_start_offset,
                    length=rem_len,
                )
            )
    return result


def _expand_a_anchor_raw_bounds(
    norm_a: NormalizedText,
    a_start: int,
    a_end: int,
    max_raw_end: Optional[int] = None,
) -> tuple[int, int]:
    """Get raw A [start, end) for normalized range [a_start, a_end), attaching natural edge punctuation."""
    raw = norm_a.raw_text
    raw_start = norm_a.orig_indices[a_start]
    raw_end = norm_a.orig_indices[a_end - 1] + 1

    # Attach immediately preceding opening quote/book mark if present.
    while raw_start > 0 and raw[raw_start - 1] in _LEADING_ANCHOR_PUNCT:
        raw_start -= 1

    limit = len(raw) if max_raw_end is None else min(len(raw), max_raw_end)
    while raw_end < limit and raw[raw_end] in _TRAILING_ANCHOR_PUNCT:
        raw_end += 1

    return raw_start, raw_end


def _advance_b_past_anchor_punct(raw_b: str, pos: int, limit: int) -> int:
    """Skip punctuation belonging to the end of the preceding A anchor in raw B."""
    cur = pos
    while cur < limit and raw_b[cur] in _TRAILING_ANCHOR_PUNCT:
        cur += 1
    return cur


def _clean_restored_slice(raw_slice: str) -> str:
    """Strip HTML provenance comments and outer whitespace without altering original glyphs/punctuation."""
    return strip_html_comments(raw_slice).strip()


def _trim_raw_span_bounds(raw_text: str, start: int, end: int) -> tuple[int, int]:
    """Trim leading/trailing whitespace from raw bounds [start, end)."""
    s, e = start, end
    while s < e and raw_text[s].isspace():
        s += 1
    while e > s and raw_text[e - 1].isspace():
        e -= 1
    return s, e


def _make_record(
    anchor_id: str,
    provenance: dict[str, Any],
    record_type: str,
    anchor_sentence: str,
    matched_a_segment: str,
    commentary_text: str,
    a_variant_text: str = "",
    needs_review: bool = False,
    review_reason: str = "",
) -> dict[str, Any]:
    explicit_refs = (
        extract_explicit_refs_regex(commentary_text) if record_type == "commentary" else []
    )
    return {
        "anchor_id": anchor_id,
        "provenance": provenance,
        "record_type": record_type,
        "anchor_sentence": anchor_sentence,
        "matched_a_segment": matched_a_segment,
        "commentary_text": commentary_text,
        "a_variant_text": a_variant_text,
        "needs_review": needs_review,
        "review_reason": review_reason,
        "explicit_refs_regex": explicit_refs,
        "explicit_refs_llm": [],
        "exegetical_types": [],
        "exegetical_summary": "",
        "verified_sources": [],
        "verification_status": "unverified_external",
    }


def _query_provenance(
    b_tracker: ProvenanceTracker,
    a_tracker: ProvenanceTracker,
    b_span: Optional[tuple[int, int]],
    a_span: Optional[tuple[int, int]],
) -> dict[str, Any]:
    if b_tracker.has_markers() and b_span is not None:
        return b_tracker.query(b_span[0], b_span[1])
    if a_tracker.has_markers() and a_span is not None:
        return a_tracker.query(a_span[0], a_span[1])
    return {
        "pdf_page_start": None,
        "pdf_page_end": None,
        "header": None,
        "orig_page": None,
    }


def _split_trailing_inline_brackets(
    raw_b: str,
    suffix_start: int,
    suffix_end: int,
    bracket_masks: Sequence[tuple[int, int]],
) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
    """Separate immediate inline bracketed commentary at the end of the final A sentence from back_matter.

    Returns (inline_commentary_span, back_matter_span).
    """
    if suffix_start >= suffix_end:
        return None, None

    if not bracket_masks:
        return None, (suffix_start, suffix_end)

    mask_starts = [s for s, _ in bracket_masks]
    cur = suffix_start
    inline_start: Optional[int] = None
    inline_end: Optional[int] = None

    while cur < suffix_end:
        # Advance past spaces/tabs/HTML comments, but stop if there is a blank line (paragraph break).
        ws_start = cur
        while cur < suffix_end and raw_b[cur] in " \t\r\n":
            cur += 1
        # If there is a paragraph break before the first bracket, treat as back_matter.
        if inline_start is None and "\n\n" in raw_b[ws_start:cur].replace("\r\n", "\n"):
            break

        # Skip an HTML comment if immediately preceding the bracket.
        if raw_b[cur:cur + 4] == "<!--":
            close_idx = raw_b.find("-->", cur + 4, suffix_end)
            if close_idx != -1:
                cur = close_idx + 3
                continue

        # Check if a bracket mask starts right at `cur`.
        m_idx = bisect.bisect_left(mask_starts, cur)
        if m_idx < len(bracket_masks) and bracket_masks[m_idx][0] == cur:
            ms, me = bracket_masks[m_idx]
            if me <= suffix_end:
                snippet = _clean_restored_slice(raw_b[ms:me])
                if inline_start is None and _BACK_MATTER_HEADING_RE.match(snippet):
                    break
                if inline_start is None:
                    inline_start = ms
                inline_end = me
                cur = me
                continue
        break

    if inline_start is not None and inline_end is not None:
        rem_start, rem_end = _trim_raw_span_bounds(raw_b, inline_end, suffix_end)
        rem_text = _clean_restored_slice(raw_b[rem_start:rem_end])
        back_span = (rem_start, rem_end) if rem_text else None
        return (inline_start, inline_end), back_span

    # Check if an unbracketed trailing segment clearly begins with a commentary cue (e.g. 疏云：/注曰：)
    # rather than a postscript (跋/後記).
    suffix_clean = _clean_restored_slice(raw_b[suffix_start:suffix_end])
    if _TRAILING_COMMENTARY_CUE_RE.match(suffix_clean) and not _BACK_MATTER_HEADING_RE.match(
        suffix_clean
    ):
        # If a later paragraph begins with a back-matter heading, split there.
        for para_break in re.finditer(r"(?:\r?\n){2,}", raw_b[suffix_start:suffix_end]):
            split_pos = suffix_start + para_break.end()
            after_text = _clean_restored_slice(raw_b[split_pos:suffix_end])
            if _BACK_MATTER_HEADING_RE.match(after_text):
                comm_end = suffix_start + para_break.start()
                return (suffix_start, comm_end), (split_pos, suffix_end)
        return (suffix_start, suffix_end), None

    return None, (suffix_start, suffix_end)


class GujiCommentarySplitter:
    """Offline deterministic ancient Chinese A/B commentary separation engine."""

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        variants_map: Optional[dict[str, str]] = None,
    ) -> None:
        cfg = dict(config or {})
        self.t2s_enabled: bool = bool(cfg.get("t2s_enabled", True))
        self.bracket_mask_enabled: bool = bool(cfg.get("bracket_mask_enabled", True))
        self.bracket_pairs: list[list[str]] = cfg.get(
            "bracket_pairs", [list(p) for p in DEFAULT_BRACKET_PAIRS]
        )
        self.max_bracket_len: int = int(cfg.get("max_bracket_len", 1500))
        self.long_text_threshold: int = int(cfg.get("long_text_threshold", 3000))
        self.ngram_size: int = int(cfg.get("ngram_size", 10))
        self.ngram_fallback_size: int = int(cfg.get("ngram_fallback_size", 8))
        self.ngram_step: int = int(cfg.get("ngram_step", 5))
        self.ngram_max_b_hits: int = int(cfg.get("ngram_max_b_hits", 3))
        self.min_anchor_len: int = int(cfg.get("min_anchor_len", 3))
        self.variant_max_len: int = int(cfg.get("variant_max_len", 6))
        self.variant_max_len_diff: int = int(cfg.get("variant_max_len_diff", 3))
        self.anchor_sentence_max_len: int = int(cfg.get("anchor_sentence_max_len", 80))

        self.normalizer = TextNormalizer(
            t2s_enabled=self.t2s_enabled,
            variants_map=variants_map,
            bracket_pairs=self.bracket_pairs,
            max_bracket_len=self.max_bracket_len,
        )

    def split(self, raw_a: str, raw_b: str, book_name: str = "book") -> SplitResult:
        """Execute two-level deterministic B - A alignment and five-category classification."""
        a_tracker = ProvenanceTracker(raw_a)
        b_tracker = ProvenanceTracker(raw_b)

        norm_a = self.normalizer.normalize(
            raw_a,
            apply_bracket_mask=False,
            comment_spans=a_tracker.comment_spans,
        )
        norm_b = self.normalizer.normalize(
            raw_b,
            apply_bracket_mask=self.bracket_mask_enabled,
            comment_spans=b_tracker.comment_spans,
        )

        len_a = len(norm_a)
        len_b = len(norm_b)

        used_lis = False
        lis_anchors: list[MatchBlock] = []
        raw_blocks: list[MatchBlock] = []

        if len_a > self.long_text_threshold:
            lis_anchors = find_lis_global_anchors(
                norm_a.norm_chars,
                norm_b.norm_chars,
                ngram_size=self.ngram_size,
                ngram_fallback_size=self.ngram_fallback_size,
                ngram_step=self.ngram_step,
                max_b_hits=self.ngram_max_b_hits,
            )
            if lis_anchors:
                used_lis = True
                prev_a = 0
                prev_b = 0
                for anchor in lis_anchors:
                    raw_blocks.extend(
                        _align_block_pair(
                            norm_a.norm_chars,
                            norm_b.norm_chars,
                            prev_a,
                            anchor.a_start,
                            prev_b,
                            anchor.b_start,
                        )
                    )
                    raw_blocks.append(anchor)
                    prev_a = anchor.a_end
                    prev_b = anchor.b_end
                raw_blocks.extend(
                    _align_block_pair(
                        norm_a.norm_chars,
                        norm_b.norm_chars,
                        prev_a,
                        len_a,
                        prev_b,
                        len_b,
                    )
                )

        if not used_lis:
            raw_blocks = _align_block_pair(norm_a.norm_chars, norm_b.norm_chars, 0, len_a, 0, len_b)

        merged_blocks = _merge_contiguous_blocks(raw_blocks)
        reliable_blocks = filter_false_anchors(
            merged_blocks,
            len_a=len_a,
            len_b=len_b,
            min_anchor_len=self.min_anchor_len,
        )
        anchors = split_blocks_at_bracket_masks(reliable_blocks, norm_b)

        slug = _sanitize_slug(book_name)
        records: list[dict[str, Any]] = []
        seq = 0

        def next_id() -> str:
            nonlocal seq
            seq += 1
            return f"{slug}_{seq:04d}"

        # Edge case: no reliable anchors at all.
        if not anchors:
            a_clean = _clean_restored_slice(raw_a)
            b_clean = _clean_restored_slice(raw_b)
            if a_clean or b_clean:
                prov = _query_provenance(
                    b_tracker, a_tracker, (0, len(raw_b)), (0, len(raw_a))
                )
                records.append(
                    _make_record(
                        anchor_id=next_id(),
                        provenance=prov,
                        record_type="unaligned_review",
                        anchor_sentence="",
                        matched_a_segment="",
                        commentary_text=b_clean,
                        a_variant_text=a_clean,
                        needs_review=True,
                        review_reason="未找到可靠正文锚点（A/B文本差异过大或无有效重叠）",
                    )
                )
            return self._build_result(
                book_name=book_name,
                records=records,
                matched_a_chars=0,
                total_a_chars=len_a,
                bracket_warnings=norm_b.bracket_warnings,
                used_lis=used_lis,
                lis_anchor_count=len(lis_anchors),
            )

        # 1. Process head before the first reliable anchor.
        first_blk = anchors[0]
        first_b_raw_start = norm_b.orig_indices[first_blk.b_start]
        first_a_raw_start = norm_a.orig_indices[first_blk.a_start]
        head_a_raw = _clean_restored_slice(raw_a[0:first_a_raw_start])
        head_b_raw = _clean_restored_slice(raw_b[0:first_b_raw_start])
        head_a_len = count_content_chars(head_a_raw)
        head_b_len = count_content_chars(head_b_raw)

        if head_a_len == 0 and head_b_len > 0:
            prov = _query_provenance(b_tracker, a_tracker, (0, first_b_raw_start), None)
            records.append(
                _make_record(
                    anchor_id=next_id(),
                    provenance=prov,
                    record_type="front_matter",
                    anchor_sentence="",
                    matched_a_segment="",
                    commentary_text=head_b_raw,
                    a_variant_text="",
                    needs_review=False,
                    review_reason="",
                )
            )
        elif head_a_len > 0 and head_b_len == 0:
            prov = _query_provenance(
                b_tracker, a_tracker, (first_b_raw_start, first_b_raw_start), (0, first_a_raw_start)
            )
            records.append(
                _make_record(
                    anchor_id=next_id(),
                    provenance=prov,
                    record_type="unaligned_review",
                    anchor_sentence="",
                    matched_a_segment="",
                    commentary_text="",
                    a_variant_text=head_a_raw,
                    needs_review=True,
                    review_reason="A侧开篇正文未在B中对齐（疑似脱文或残缺）",
                )
            )
        elif head_a_len > 0 and head_b_len > 0:
            if (
                head_a_len <= self.variant_max_len
                and head_b_len <= self.variant_max_len
                and abs(head_a_len - head_b_len) <= self.variant_max_len_diff
            ):
                prov = _query_provenance(
                    b_tracker, a_tracker, (0, first_b_raw_start), (0, first_a_raw_start)
                )
                records.append(
                    _make_record(
                        anchor_id=next_id(),
                        provenance=prov,
                        record_type="variant",
                        anchor_sentence="",
                        matched_a_segment="",
                        commentary_text=head_b_raw,
                        a_variant_text=head_a_raw,
                        needs_review=True,
                        review_reason="疑似正文异文或OCR差异",
                    )
                )
            else:
                prov_b = _query_provenance(b_tracker, a_tracker, (0, first_b_raw_start), None)
                records.append(
                    _make_record(
                        anchor_id=next_id(),
                        provenance=prov_b,
                        record_type="front_matter",
                        anchor_sentence="",
                        matched_a_segment="",
                        commentary_text=head_b_raw,
                        a_variant_text="",
                        needs_review=True,
                        review_reason="B侧篇首文本前存在未对齐的A侧开篇正文",
                    )
                )
                prov_a = _query_provenance(
                    b_tracker,
                    a_tracker,
                    (first_b_raw_start, first_b_raw_start),
                    (0, first_a_raw_start),
                )
                records.append(
                    _make_record(
                        anchor_id=next_id(),
                        provenance=prov_a,
                        record_type="unaligned_review",
                        anchor_sentence="",
                        matched_a_segment="",
                        commentary_text="",
                        a_variant_text=head_a_raw,
                        needs_review=True,
                        review_reason="A侧开篇正文未在B中对齐（疑似脱文或篇首异文）",
                    )
                )

        # Helper to restore matched_a_segment cleanly for anchor index i.
        def get_anchor_a_segment(blk_idx: int) -> str:
            blk = anchors[blk_idx]
            next_a_raw_start = (
                norm_a.orig_indices[anchors[blk_idx + 1].a_start]
                if blk_idx + 1 < len(anchors)
                else len(raw_a)
            )
            a_raw_s, a_raw_e = _expand_a_anchor_raw_bounds(
                norm_a, blk.a_start, blk.a_end, max_raw_end=next_a_raw_start
            )
            return _clean_restored_slice(raw_a[a_raw_s:a_raw_e])

        # 2. Process gaps between consecutive reliable anchors.
        for i in range(len(anchors) - 1):
            curr_blk = anchors[i]
            next_blk = anchors[i + 1]

            # Raw A gap [a_gap_raw_start, a_gap_raw_end)
            if curr_blk.a_end < next_blk.a_start:
                a_gap_raw_s = norm_a.orig_indices[curr_blk.a_end]
                a_gap_raw_e = norm_a.orig_indices[next_blk.a_start - 1] + 1
                span_a_text = _clean_restored_slice(raw_a[a_gap_raw_s:a_gap_raw_e])
                span_a_span: Optional[tuple[int, int]] = (a_gap_raw_s, a_gap_raw_e)
            else:
                span_a_text = ""
                span_a_span = None

            # Raw B gap [b_gap_raw_start, b_gap_raw_end)
            b_prev_end = norm_b.orig_indices[curr_blk.b_end - 1] + 1
            b_next_start = norm_b.orig_indices[next_blk.b_start]
            b_gap_raw_s = _advance_b_past_anchor_punct(raw_b, b_prev_end, b_next_start)
            b_gap_raw_s, b_gap_raw_e = _trim_raw_span_bounds(raw_b, b_gap_raw_s, b_next_start)
            span_b_text = _clean_restored_slice(raw_b[b_gap_raw_s:b_gap_raw_e])

            len_gap_a = count_content_chars(span_a_text)
            len_gap_b = count_content_chars(span_b_text)

            if len_gap_a == 0 and len_gap_b == 0:
                continue

            matched_a_seg = get_anchor_a_segment(i)
            anchor_sent = extract_anchor_sentence(
                matched_a_seg, max_len=self.anchor_sentence_max_len
            )
            b_span_for_prov = (
                (b_gap_raw_s, b_gap_raw_e)
                if len_gap_b > 0
                else (b_prev_end, b_prev_end)
            )
            prov = _query_provenance(b_tracker, a_tracker, b_span_for_prov, span_a_span)

            record = self._classify_gap(
                anchor_id=next_id(),
                provenance=prov,
                anchor_sentence=anchor_sent,
                matched_a_segment=matched_a_seg,
                span_a_text=span_a_text,
                span_b_text=span_b_text,
                len_gap_a=len_gap_a,
                len_gap_b=len_gap_b,
            )
            records.append(record)

        # 3. Process tail after the last reliable anchor.
        last_blk = anchors[-1]
        last_a_seg = get_anchor_a_segment(len(anchors) - 1)
        last_anchor_sent = extract_anchor_sentence(
            last_a_seg, max_len=self.anchor_sentence_max_len
        )

        # Unaligned A tail
        if last_blk.a_end < len_a:
            tail_a_raw_s = norm_a.orig_indices[last_blk.a_end]
            tail_a_raw_e = len(raw_a)
            tail_a_text = _clean_restored_slice(raw_a[tail_a_raw_s:tail_a_raw_e])
            tail_a_span: Optional[tuple[int, int]] = (tail_a_raw_s, tail_a_raw_e)
        else:
            tail_a_text = ""
            tail_a_span = None
        tail_a_len = count_content_chars(tail_a_text)

        # Raw B tail
        b_last_end = norm_b.orig_indices[last_blk.b_end - 1] + 1
        b_tail_start = _advance_b_past_anchor_punct(raw_b, b_last_end, len(raw_b))
        b_tail_s, b_tail_e = _trim_raw_span_bounds(raw_b, b_tail_start, len(raw_b))
        tail_b_text = _clean_restored_slice(raw_b[b_tail_s:b_tail_e])
        tail_b_len = count_content_chars(tail_b_text)

        if tail_a_len == 0 and tail_b_len > 0:
            inline_span, back_span = _split_trailing_inline_brackets(
                raw_b, b_tail_s, b_tail_e, norm_b.bracket_masks
            )
            if inline_span is not None:
                inline_text = _clean_restored_slice(raw_b[inline_span[0] : inline_span[1]])
                if count_content_chars(inline_text) > 0:
                    prov = _query_provenance(b_tracker, a_tracker, inline_span, None)
                    records.append(
                        _make_record(
                            anchor_id=next_id(),
                            provenance=prov,
                            record_type="commentary",
                            anchor_sentence=last_anchor_sent,
                            matched_a_segment=last_a_seg,
                            commentary_text=inline_text,
                            a_variant_text="",
                            needs_review=False,
                            review_reason="",
                        )
                    )
            if back_span is not None:
                back_text = _clean_restored_slice(raw_b[back_span[0] : back_span[1]])
                if count_content_chars(back_text) > 0:
                    prov = _query_provenance(b_tracker, a_tracker, back_span, None)
                    records.append(
                        _make_record(
                            anchor_id=next_id(),
                            provenance=prov,
                            record_type="back_matter",
                            anchor_sentence="",
                            matched_a_segment="",
                            commentary_text=back_text,
                            a_variant_text="",
                            needs_review=False,
                            review_reason="",
                        )
                    )
        elif tail_a_len > 0 and tail_b_len == 0:
            prov = _query_provenance(
                b_tracker, a_tracker, (b_last_end, b_last_end), tail_a_span
            )
            records.append(
                _make_record(
                    anchor_id=next_id(),
                    provenance=prov,
                    record_type="unaligned_review",
                    anchor_sentence=last_anchor_sent,
                    matched_a_segment=last_a_seg,
                    commentary_text="",
                    a_variant_text=tail_a_text,
                    needs_review=True,
                    review_reason="A侧篇末正文未在B中对齐（疑似脱文或残缺）",
                )
            )
        elif tail_a_len > 0 and tail_b_len > 0:
            prov = _query_provenance(b_tracker, a_tracker, (b_tail_s, b_tail_e), tail_a_span)
            records.append(
                self._classify_gap(
                    anchor_id=next_id(),
                    provenance=prov,
                    anchor_sentence=last_anchor_sent,
                    matched_a_segment=last_a_seg,
                    span_a_text=tail_a_text,
                    span_b_text=tail_b_text,
                    len_gap_a=tail_a_len,
                    len_gap_b=tail_b_len,
                )
            )

        matched_a_chars = sum(blk.length for blk in anchors)
        return self._build_result(
            book_name=book_name,
            records=records,
            matched_a_chars=matched_a_chars,
            total_a_chars=len_a,
            bracket_warnings=norm_b.bracket_warnings,
            used_lis=used_lis,
            lis_anchor_count=len(lis_anchors),
        )

    def _classify_gap(
        self,
        anchor_id: str,
        provenance: dict[str, Any],
        anchor_sentence: str,
        matched_a_segment: str,
        span_a_text: str,
        span_b_text: str,
        len_gap_a: int,
        len_gap_b: int,
    ) -> dict[str, Any]:
        """Classify a gap between reliable anchors into commentary, variant, or unaligned_review."""
        # Case 1: Pure B insertion -> commentary (Situation A)
        if len_gap_a == 0 and len_gap_b > 0:
            return _make_record(
                anchor_id=anchor_id,
                provenance=provenance,
                record_type="commentary",
                anchor_sentence=anchor_sentence,
                matched_a_segment=matched_a_segment,
                commentary_text=span_b_text,
                a_variant_text="",
                needs_review=False,
                review_reason="",
            )

        # Case 2: Both non-empty and within variant thresholds -> variant
        if (
            1 <= len_gap_a <= self.variant_max_len
            and 1 <= len_gap_b <= self.variant_max_len
            and abs(len_gap_a - len_gap_b) <= self.variant_max_len_diff
        ):
            return _make_record(
                anchor_id=anchor_id,
                provenance=provenance,
                record_type="variant",
                anchor_sentence=anchor_sentence,
                matched_a_segment=matched_a_segment,
                commentary_text=span_b_text,
                a_variant_text=span_a_text,
                needs_review=True,
                review_reason="疑似正文异文或OCR差异",
            )

        # Case 3: Mixed replace block (short A + longer B) -> commentary with preserved a_variant_text (Situation B)
        if (
            1 <= len_gap_a <= self.variant_max_len
            and len_gap_b > len_gap_a
            and (
                len_gap_b > self.variant_max_len
                or (len_gap_b - len_gap_a) > self.variant_max_len_diff
            )
        ):
            return _make_record(
                anchor_id=anchor_id,
                provenance=provenance,
                record_type="commentary",
                anchor_sentence=anchor_sentence,
                matched_a_segment=matched_a_segment,
                commentary_text=span_b_text,
                a_variant_text=span_a_text,
                needs_review=True,
                review_reason="注文前疑似夹杂正文异文",
            )

        # Case 4: Unaligned A segment (long A mismatch or B deletion) -> unaligned_review
        if len_gap_b == 0:
            reason = (
                "B文本疑似脱文（A侧长段正文缺失）"
                if len_gap_a > self.variant_max_len
                else "B文本疑似短脱文（A侧正文在B中缺失）"
            )
        elif len_gap_a > self.variant_max_len:
            reason = "A侧长段正文未在B中对齐（疑似脱文、错页或版面错乱）"
        else:
            reason = "A/B差异片段长度悬殊（B侧疑似脱文或版面错乱）"

        return _make_record(
            anchor_id=anchor_id,
            provenance=provenance,
            record_type="unaligned_review",
            anchor_sentence=anchor_sentence,
            matched_a_segment=matched_a_segment,
            commentary_text=span_b_text,
            a_variant_text=span_a_text,
            needs_review=True,
            review_reason=reason,
        )

    def _build_result(
        self,
        book_name: str,
        records: list[dict[str, Any]],
        matched_a_chars: int,
        total_a_chars: int,
        bracket_warnings: list[str],
        used_lis: bool,
        lis_anchor_count: int,
    ) -> SplitResult:
        counts = Counter(r["record_type"] for r in records)
        needs_review_count = sum(1 for r in records if r["needs_review"])
        coverage_pct = (matched_a_chars / total_a_chars * 100.0) if total_a_chars > 0 else 0.0

        stats = {
            "total_records": len(records),
            "commentary_count": counts["commentary"],
            "variant_count": counts["variant"],
            "front_matter_count": counts["front_matter"],
            "back_matter_count": counts["back_matter"],
            "front_back_count": counts["front_matter"] + counts["back_matter"],
            "unaligned_review_count": counts["unaligned_review"],
            "needs_review_count": needs_review_count,
            "matched_a_chars": matched_a_chars,
            "total_a_chars": total_a_chars,
            "a_coverage_pct": round(coverage_pct, 2),
            "bracket_warning_count": len(bracket_warnings),
            "used_lis": used_lis,
            "lis_anchor_count": lis_anchor_count,
        }
        return SplitResult(
            book_name=book_name,
            records=records,
            stats=stats,
            bracket_warnings=bracket_warnings,
            used_lis=used_lis,
            lis_anchor_count=lis_anchor_count,
        )
