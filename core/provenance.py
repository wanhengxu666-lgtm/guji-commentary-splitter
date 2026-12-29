"""HTML page provenance comment parser and interval page-range tracker."""

from __future__ import annotations

import bisect
from dataclasses import dataclass
import re
from typing import Any, Optional

HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)

# Format 1: <!-- PDF_Page: 12 | Header: 卷五 | Orig_Page: 五下 -->
_FULL_PAGE_KV_RE = re.compile(
    r"^\s*<!--\s*(?P<body>.*?)\s*-->\s*$",
    re.DOTALL,
)
_KV_FIELD_RE = re.compile(
    r"(?P<key>PDF_Page|Header|Orig_Page)\s*:\s*(?P<val>[^|]+)",
    re.IGNORECASE,
)

# Format 2: <!-- Page 12 --> (also accepts <!-- Page: 12 -->)
_SIMPLE_PAGE_RE = re.compile(
    r"^\s*<!--\s*Page\s*:?\s*(?P<page>\d+)\s*-->\s*$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ProvenanceMarker:
    """Single HTML page provenance marker with exact character offsets."""

    start: int
    end: int
    pdf_page: Optional[int]
    header: Optional[str]
    orig_page: Optional[str]
    raw: str


def strip_html_comments(text: str) -> str:
    """Remove HTML comment tags while preserving all surrounding original text."""
    if "<!--" not in text:
        return text
    return HTML_COMMENT_RE.sub("", text)


def _parse_provenance_comment(raw_comment: str, start: int, end: int) -> Optional[ProvenanceMarker]:
    """Parse a single HTML comment if it matches either supported provenance format."""
    simple_match = _SIMPLE_PAGE_RE.match(raw_comment)
    if simple_match:
        return ProvenanceMarker(
            start=start,
            end=end,
            pdf_page=int(simple_match.group("page")),
            header=None,
            orig_page=None,
            raw=raw_comment,
        )

    full_match = _FULL_PAGE_KV_RE.match(raw_comment)
    if not full_match:
        return None

    body = full_match.group("body")
    fields: dict[str, str] = {}
    for kv in _KV_FIELD_RE.finditer(body):
        key = kv.group("key").lower()
        val = kv.group("val").strip()
        if val:
            fields[key] = val

    if "pdf_page" not in fields:
        return None

    page_digits = re.search(r"\d+", fields["pdf_page"])
    if not page_digits:
        return None

    return ProvenanceMarker(
        start=start,
        end=end,
        pdf_page=int(page_digits.group(0)),
        header=fields.get("header") or None,
        orig_page=fields.get("orig_page") or None,
        raw=raw_comment,
    )


class ProvenanceTracker:
    """Scans and tracks HTML provenance comments in a raw text document."""

    def __init__(self, raw_text: str) -> None:
        self.raw_text = raw_text
        self.comment_spans: list[tuple[int, int]] = []
        self.markers: list[ProvenanceMarker] = []
        self._marker_starts: list[int] = []
        self._scan()

    def _scan(self) -> None:
        for match in HTML_COMMENT_RE.finditer(self.raw_text):
            start, end = match.start(), match.end()
            self.comment_spans.append((start, end))
            marker = _parse_provenance_comment(match.group(0), start, end)
            if marker is not None:
                self.markers.append(marker)
                self._marker_starts.append(start)

    def has_markers(self) -> bool:
        return bool(self.markers)

    def _advance_past_leading_ws_and_comments(self, pos: int, limit: int) -> int:
        """Advance start position past leading whitespace and HTML comments within [pos, limit)."""
        text = self.raw_text
        comment_starts = [s for s, _ in self.comment_spans]
        cur = pos
        while cur < limit:
            if text[cur].isspace():
                cur += 1
                continue
            idx = bisect.bisect_right(comment_starts, cur) - 1
            if idx >= 0:
                cs, ce = self.comment_spans[idx]
                if cs <= cur < ce:
                    cur = min(ce, limit)
                    continue
            break
        return cur

    def _retreat_past_trailing_ws_and_comments(self, pos: int, floor: int) -> int:
        """Retreat exclusive end position past trailing whitespace and HTML comments within [floor, pos)."""
        text = self.raw_text
        comment_ends = [e for _, e in self.comment_spans]
        cur = pos
        while cur > floor:
            if text[cur - 1].isspace():
                cur -= 1
                continue
            idx = bisect.bisect_left(comment_ends, cur)
            if idx < len(self.comment_spans):
                cs, ce = self.comment_spans[idx]
                if cs < cur <= ce:
                    cur = max(cs, floor)
                    continue
            if idx > 0:
                cs, ce = self.comment_spans[idx - 1]
                if cs < cur <= ce:
                    cur = max(cs, floor)
                    continue
            break
        return cur

    def query(self, start_idx: int, end_idx: int) -> dict[str, Any]:
        """Query start/end provenance metadata for raw text interval [start_idx, end_idx)."""
        empty: dict[str, Any] = {
            "pdf_page_start": None,
            "pdf_page_end": None,
            "header": None,
            "orig_page": None,
        }
        if not self.markers:
            return empty

        n = len(self.raw_text)
        s = max(0, min(start_idx, n))
        e = max(s, min(end_idx, n))

        if s < e:
            eff_s = self._advance_past_leading_ws_and_comments(s, e)
            eff_e = self._retreat_past_trailing_ws_and_comments(e, eff_s)
            if eff_s >= eff_e:
                eff_s, eff_e = s, e
        else:
            eff_s, eff_e = s, e

        # Start marker: last marker starting at or before eff_s.
        start_pos = bisect.bisect_right(self._marker_starts, eff_s) - 1
        start_marker: Optional[ProvenanceMarker] = (
            self.markers[start_pos] if start_pos >= 0 else None
        )

        # If text begins before first marker, check if any marker falls inside [eff_s, eff_e).
        if start_marker is None and eff_s < eff_e:
            inside_pos = bisect.bisect_left(self._marker_starts, eff_s)
            if inside_pos < len(self.markers) and self.markers[inside_pos].start < eff_e:
                start_marker = self.markers[inside_pos]

        # End marker: last marker starting strictly before eff_e (or <= eff_s for point query).
        if eff_e > eff_s:
            end_pos = bisect.bisect_left(self._marker_starts, eff_e) - 1
        else:
            end_pos = start_pos

        end_marker: Optional[ProvenanceMarker] = (
            self.markers[end_pos] if end_pos >= 0 else start_marker
        )

        if start_marker is None and end_marker is None:
            return empty

        if start_marker is None:
            start_marker = end_marker
        if end_marker is None:
            end_marker = start_marker

        assert start_marker is not None and end_marker is not None

        pdf_page_start = start_marker.pdf_page
        pdf_page_end = end_marker.pdf_page if end_marker.pdf_page is not None else pdf_page_start

        header = _merge_meta(start_marker.header, end_marker.header, sep=" / ")
        orig_page = _merge_meta(start_marker.orig_page, end_marker.orig_page, sep="-")

        return {
            "pdf_page_start": pdf_page_start,
            "pdf_page_end": pdf_page_end,
            "header": header,
            "orig_page": orig_page,
        }


def _merge_meta(start_val: Optional[str], end_val: Optional[str], sep: str) -> Optional[str]:
    if start_val and end_val:
        if start_val == end_val:
            return start_val
        return f"{start_val}{sep}{end_val}"
    return start_val or end_val or None
