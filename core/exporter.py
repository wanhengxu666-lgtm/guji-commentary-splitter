"""Standardized exporters: JSONL (15-field schema), Markdown views, and 3-sheet Excel workbook."""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from typing import Any, Sequence

from openpyxl import Workbook
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from core.splitter import SplitResult

RECORD_SCHEMA_KEYS: tuple[str, ...] = (
    "anchor_id",
    "provenance",
    "record_type",
    "anchor_sentence",
    "matched_a_segment",
    "commentary_text",
    "a_variant_text",
    "needs_review",
    "review_reason",
    "explicit_refs_regex",
    "explicit_refs_llm",
    "exegetical_types",
    "exegetical_summary",
    "verified_sources",
    "verification_status",
)

EXEGETICAL_TYPE_ORDER: tuple[str, ...] = (
    "音训",
    "词义疏通",
    "史实考证",
    "校勘异文",
    "义理发挥",
    "章句结构",
    "其他",
)

EXPORT_FILENAMES: tuple[str, ...] = (
    "records.jsonl",
    "parallel_view.md",
    "commentary_only.md",
    "review_queue.md",
    "split_report.xlsx",
)

_RECORD_TYPE_LABELS: dict[str, str] = {
    "commentary": "注文",
    "variant": "疑似正文异文/OCR差异",
    "unaligned_review": "低置信度待复核",
    "front_matter": "篇首序跋/凡例目录",
    "back_matter": "篇末跋文/附识",
}


def _safe_dir_name(book_name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|]+', "_", book_name.strip()).strip(" .")
    return cleaned or "unnamed_book"


def _format_provenance(prov: dict[str, Any]) -> str:
    p_start = prov.get("pdf_page_start")
    p_end = prov.get("pdf_page_end")
    header = prov.get("header")
    orig_page = prov.get("orig_page")

    parts: list[str] = []
    if p_start is not None:
        if p_end is not None and p_end != p_start:
            parts.append(f"PDF p.{p_start}–{p_end}")
        else:
            parts.append(f"PDF p.{p_start}")
    if header:
        parts.append(f"版心：{header}")
    if orig_page:
        parts.append(f"原页：{orig_page}")
    return " | ".join(parts) if parts else "无页码注释"


def _sanitize_excel_value(val: Any) -> Any:
    if isinstance(val, str):
        return ILLEGAL_CHARACTERS_RE.sub("", val)
    return val


def _truncate_preview(text: str, limit: int = 160) -> str:
    single = re.sub(r"\s+", " ", text).strip()
    if len(single) <= limit:
        return single
    return single[:limit] + "……"


def _format_llm_refs_readable(llm_refs: Sequence[Any]) -> str:
    parts: list[str] = []
    for item in llm_refs:
        if isinstance(item, dict):
            src = str(item.get("source", "")).strip()
            rtype = str(item.get("ref_type", "")).strip()
            span = str(item.get("verbatim_span", "")).strip()
            if src:
                if rtype and span:
                    parts.append(f"{src}（{rtype}：「{span}」）")
                elif rtype:
                    parts.append(f"{src}（{rtype}）")
                else:
                    parts.append(src)
        elif item:
            parts.append(str(item))
    return "；".join(parts)


def _normalize_record_schema(record: dict[str, Any]) -> dict[str, Any]:
    """Ensure every exported record strictly follows the fixed 15-field JSONL schema."""
    prov = record.get("provenance") or {}
    normalized_prov = {
        "pdf_page_start": prov.get("pdf_page_start"),
        "pdf_page_end": prov.get("pdf_page_end"),
        "header": prov.get("header"),
        "orig_page": prov.get("orig_page"),
    }
    return {
        "anchor_id": str(record.get("anchor_id", "")),
        "provenance": normalized_prov,
        "record_type": str(record.get("record_type", "")),
        "anchor_sentence": str(record.get("anchor_sentence", "")),
        "matched_a_segment": str(record.get("matched_a_segment", "")),
        "commentary_text": str(record.get("commentary_text", "")),
        "a_variant_text": str(record.get("a_variant_text", "")),
        "needs_review": bool(record.get("needs_review", False)),
        "review_reason": str(record.get("review_reason", "")),
        "explicit_refs_regex": list(record.get("explicit_refs_regex", [])),
        "explicit_refs_llm": list(record.get("explicit_refs_llm", [])),
        "exegetical_types": list(record.get("exegetical_types", [])),
        "exegetical_summary": str(record.get("exegetical_summary", "")),
        "verified_sources": list(record.get("verified_sources", [])),
        "verification_status": str(record.get("verification_status", "unverified_external")),
    }


def export_records_jsonl(records: Sequence[dict[str, Any]], path: Path) -> None:
    """Export 1. records.jsonl with strict fixed schema."""
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for rec in records:
            normalized = _normalize_record_schema(rec)
            f.write(json.dumps(normalized, ensure_ascii=False) + "\n")


def export_parallel_view_md(result: SplitResult, path: Path) -> None:
    """Export 2. parallel_view.md: parallel text & commentary view (with optional Phase 2 annotations)."""
    stats = result.stats
    analyzed_count = sum(
        1
        for r in result.records
        if r.get("record_type") == "commentary"
        and (r.get("exegetical_types") or r.get("exegetical_summary"))
    )
    lines: list[str] = [
        f"# 《{result.book_name}》正文与注文逐条对照版",
        "",
        f"- 总记录数：{stats['total_records']} | 注文数：{stats['commentary_count']} | "
        f"异文数：{stats['variant_count']} | 序跋数：{stats['front_back_count']} | "
        f"待复核数：{stats['needs_review_count']} | A 正文覆盖率：{stats['a_coverage_pct']:.2f}% | "
        f"已分析注文：{analyzed_count}",
        "",
        "---",
        "",
    ]

    for rec in result.records:
        rtype = rec["record_type"]
        label = _RECORD_TYPE_LABELS.get(rtype, rtype)
        prov_str = _format_provenance(rec["provenance"])
        review_badge = " **[待复核]**" if rec["needs_review"] else ""

        lines.append(f"## [{rec['anchor_id']}] {label}{review_badge}")
        lines.append(f"- **页码溯源**：{prov_str}")
        if rec["needs_review"] and rec["review_reason"]:
            lines.append(f"- **复核原因**：{rec['review_reason']}")
        if rec["anchor_sentence"]:
            lines.append(f"- **原典锚点句**：{rec['anchor_sentence']}")
        if rec["matched_a_segment"] and rec["matched_a_segment"] != rec["anchor_sentence"]:
            lines.append(f"- **完整匹配正文段**：{rec['matched_a_segment']}")
        if rec["a_variant_text"]:
            lines.append(f"- **A 侧底本异文/未对齐段**：`{rec['a_variant_text']}`")
            lines.append(f"- **B 侧对应文本**：{rec['commentary_text'] or '（空）'}")
        else:
            lines.append("- **B 侧注文/内容**：")
            lines.append("")
            for para in (rec["commentary_text"] or "（空）").splitlines():
                lines.append(f"  > {para}")
        if rec.get("explicit_refs_regex"):
            refs_str = "、".join(rec["explicit_refs_regex"])
            lines.append(f"- **离线正则明引**：{refs_str}")
        if rec.get("exegetical_types"):
            tags = " ".join(f"`{t}`" for t in rec["exegetical_types"])
            lines.append(f"- **注解体例**：{tags}")
        if rec.get("exegetical_summary"):
            lines.append(f"- **注解思路摘要**：{rec['exegetical_summary']}")
        if rec.get("explicit_refs_llm"):
            lines.append(f"- **LLM 显性明引**：{_format_llm_refs_readable(rec['explicit_refs_llm'])}")
        lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def export_commentary_only_md(result: SplitResult, path: Path) -> None:
    """Export 3. commentary_only.md: pure commentary records only."""
    commentaries = [r for r in result.records if r["record_type"] == "commentary"]
    lines: list[str] = [
        f"# 《{result.book_name}》纯注文汇总",
        "",
        f"- 注文总条数：{len(commentaries)}",
        "",
        "---",
        "",
    ]

    if not commentaries:
        lines.append('_本次未提取到 `record_type == "commentary"` 的记录。_')
        lines.append("")
    else:
        for rec in commentaries:
            prov_str = _format_provenance(rec["provenance"])
            review_badge = " **[待复核]**" if rec["needs_review"] else ""
            lines.append(f"### [{rec['anchor_id']}] ({prov_str}){review_badge}")
            if rec["anchor_sentence"]:
                lines.append(f"- **所系原文**：{rec['anchor_sentence']}")
            if rec.get("explicit_refs_regex"):
                lines.append(f"- **离线明引**：{'、'.join(rec['explicit_refs_regex'])}")
            if rec.get("exegetical_types"):
                lines.append(f"- **注解体例**：{'、'.join(rec['exegetical_types'])}")
            if rec.get("exegetical_summary"):
                lines.append(f"- **注解思路摘要**：{rec['exegetical_summary']}")
            lines.append("")
            lines.append(rec["commentary_text"])
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def export_review_queue_md(result: SplitResult, path: Path) -> None:
    """Export 4. review_queue.md: focused human-review checklist."""
    review_commentaries = [
        r for r in result.records if r["record_type"] == "commentary" and r["needs_review"]
    ]
    variants = [r for r in result.records if r["record_type"] == "variant"]
    unaligned = [r for r in result.records if r["record_type"] == "unaligned_review"]
    front_back = [
        r for r in result.records if r["record_type"] in ("front_matter", "back_matter")
    ]

    lines: list[str] = [
        f"# 《{result.book_name}》人工复核清单",
        "",
        "## 一、复核概览",
        f"- 需复核记录总数（`needs_review == true`）：{result.stats['needs_review_count']}",
        f"- 注文前夹杂异文（`commentary` + `needs_review`）：{len(review_commentaries)}",
        f"- 疑似正文异文 / OCR 差异（`variant`）：{len(variants)}",
        f"- 低置信度未对齐段（`unaligned_review`）：{len(unaligned)}",
        f"- 序言 / 跋文摘要（`front_matter` / `back_matter`）：{len(front_back)}",
        f"- 平衡括号防吞书告警数：{len(result.bracket_warnings)}",
        "",
    ]

    if result.bracket_warnings:
        lines.append("## 二、括号掩码告警记录")
        for w in result.bracket_warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append("## 三、注文前疑似夹杂异文（`commentary` 且 `needs_review == true`）")
    if not review_commentaries:
        lines.append("- 无")
    else:
        for rec in review_commentaries:
            prov_str = _format_provenance(rec["provenance"])
            lines.append(f"- **[{rec['anchor_id']}]**（{prov_str}）| 原因：{rec['review_reason']}")
            if rec["anchor_sentence"]:
                lines.append(f"  - 锚点句：{rec['anchor_sentence']}")
            lines.append(f"  - A 侧异文：`{rec['a_variant_text']}`")
            lines.append(f"  - B 侧文本：{_truncate_preview(rec['commentary_text'], 240)}")
    lines.append("")

    lines.append("## 四、疑似正文异文 / OCR 差异（`variant`）")
    if not variants:
        lines.append("- 无")
    else:
        for rec in variants:
            prov_str = _format_provenance(rec["provenance"])
            lines.append(f"- **[{rec['anchor_id']}]**（{prov_str}）| 原因：{rec['review_reason']}")
            if rec["anchor_sentence"]:
                lines.append(f"  - 锚点句：{rec['anchor_sentence']}")
            lines.append(
                f"  - A 底本：`{rec['a_variant_text']}`  ⇄  B 注本：`{rec['commentary_text']}`"
            )
    lines.append("")

    lines.append("## 五、低置信度未对齐段（`unaligned_review`）")
    if not unaligned:
        lines.append("- 无")
    else:
        for rec in unaligned:
            prov_str = _format_provenance(rec["provenance"])
            lines.append(f"- **[{rec['anchor_id']}]**（{prov_str}）| 原因：{rec['review_reason']}")
            if rec["anchor_sentence"]:
                lines.append(f"  - 前置锚点句：{rec['anchor_sentence']}")
            if rec["a_variant_text"]:
                lines.append(f"  - A 侧未对齐：{_truncate_preview(rec['a_variant_text'], 200)}")
            if rec["commentary_text"]:
                lines.append(f"  - B 侧对应段：{_truncate_preview(rec['commentary_text'], 200)}")
    lines.append("")

    lines.append("## 六、序言与跋文摘要（`front_matter` / `back_matter`）")
    if not front_back:
        lines.append("- 无")
    else:
        for rec in front_back:
            prov_str = _format_provenance(rec["provenance"])
            label = _RECORD_TYPE_LABELS.get(rec["record_type"], rec["record_type"])
            lines.append(
                f"- **[{rec['anchor_id']}]** [{label}]（{prov_str}，共 {len(rec['commentary_text'])} 字）"
            )
            lines.append(f"  - 摘要：{_truncate_preview(rec['commentary_text'], 180)}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


def export_split_report_xlsx(result: SplitResult, path: Path) -> None:
    """Export 5. split_report.xlsx with 3 sheets:
    1. 分离明细表
    2. 明引书目频次表
    3. 注解体例分布统计
    """
    wb = Workbook()

    header_font = Font(name="Microsoft YaHei", bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="2F5597", end_color="2F5597", fill_type="solid")
    body_font = Font(name="Microsoft YaHei", size=10)
    review_fill = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
    notice_fill = PatternFill(start_color="EDEDED", end_color="EDEDED", fill_type="solid")
    wrap_top = Alignment(vertical="top", wrap_text=True)
    header_align = Alignment(horizontal="center", vertical="center", wrap_text=True)

    # ------------------------------------------------------------------
    # Sheet 1: 分离明细表 (all schema fields)
    # ------------------------------------------------------------------
    ws_detail = wb.active
    assert ws_detail is not None
    ws_detail.title = "分离明细表"

    detail_headers = [
        "anchor_id",
        "pdf_page_start",
        "pdf_page_end",
        "header",
        "orig_page",
        "record_type",
        "anchor_sentence",
        "matched_a_segment",
        "commentary_text",
        "a_variant_text",
        "needs_review",
        "review_reason",
        "explicit_refs_regex",
        "explicit_refs_llm",
        "exegetical_types",
        "exegetical_summary",
        "verified_sources",
        "verification_status",
    ]
    ws_detail.append(detail_headers)
    for col_idx in range(1, len(detail_headers) + 1):
        cell = ws_detail.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align

    # Aggregators for Sheet 2 & Sheet 3
    # Keyed by (ref_label, source_channel) or unified by ref_label with regex/llm counts
    regex_counter: Counter[str] = Counter()
    llm_counter: Counter[str] = Counter()
    ref_kinds: dict[str, set[str]] = defaultdict(set)
    ref_anchors: dict[str, list[str]] = defaultdict(list)

    exegetical_counter: Counter[str] = Counter()
    analyzed_commentary_count = 0

    for row_idx, raw_rec in enumerate(result.records, start=2):
        rec = _normalize_record_schema(raw_rec)
        prov = rec["provenance"]

        for ref in rec["explicit_refs_regex"]:
            regex_counter[ref] += 1
            kind = "书名号明引" if (ref.startswith("《") and ref.endswith("》")) else "引述引导词"
            ref_kinds[ref].add(kind)
            if rec["anchor_id"] not in ref_anchors[ref] and len(ref_anchors[ref]) < 10:
                ref_anchors[ref].append(rec["anchor_id"])

        for llm_ref in rec["explicit_refs_llm"]:
            if isinstance(llm_ref, dict):
                src = str(llm_ref.get("source", "")).strip()
                rtype = str(llm_ref.get("ref_type", "")).strip() or "LLM明引"
            else:
                src = str(llm_ref).strip()
                rtype = "LLM明引"
            if not src:
                continue
            llm_counter[src] += 1
            ref_kinds[src].add(rtype)
            if rec["anchor_id"] not in ref_anchors[src] and len(ref_anchors[src]) < 10:
                ref_anchors[src].append(rec["anchor_id"])

        if rec["record_type"] == "commentary" and (
            rec["exegetical_types"] or rec["exegetical_summary"]
        ):
            analyzed_commentary_count += 1
            for etype in rec["exegetical_types"]:
                exegetical_counter[etype] += 1

        llm_refs_cell = (
            _format_llm_refs_readable(rec["explicit_refs_llm"])
            if rec["explicit_refs_llm"]
            else ""
        )
        exeg_types_cell = "、".join(rec["exegetical_types"]) if rec["exegetical_types"] else ""

        row_values = [
            rec["anchor_id"],
            prov["pdf_page_start"],
            prov["pdf_page_end"],
            prov["header"] or "",
            prov["orig_page"] or "",
            rec["record_type"],
            rec["anchor_sentence"],
            rec["matched_a_segment"],
            rec["commentary_text"],
            rec["a_variant_text"],
            "TRUE" if rec["needs_review"] else "FALSE",
            rec["review_reason"],
            "; ".join(rec["explicit_refs_regex"]),
            llm_refs_cell,
            exeg_types_cell,
            rec["exegetical_summary"],
            json.dumps(rec["verified_sources"], ensure_ascii=False),
            rec["verification_status"],
        ]
        ws_detail.append([_sanitize_excel_value(v) for v in row_values])
        for col_idx in range(1, len(detail_headers) + 1):
            cell = ws_detail.cell(row=row_idx, column=col_idx)
            cell.font = body_font
            cell.alignment = wrap_top
            if rec["needs_review"]:
                cell.fill = review_fill

    ws_detail.freeze_panes = "A2"
    ws_detail.auto_filter.ref = (
        f"A1:{get_column_letter(len(detail_headers))}{max(1, len(result.records) + 1)}"
    )

    detail_widths = {
        1: 18,
        2: 14,
        3: 14,
        4: 14,
        5: 14,
        6: 18,
        7: 34,
        8: 40,
        9: 52,
        10: 24,
        11: 12,
        12: 26,
        13: 26,
        14: 34,
        15: 22,
        16: 38,
        17: 18,
        18: 22,
    }
    for col_idx, width in detail_widths.items():
        ws_detail.column_dimensions[get_column_letter(col_idx)].width = width

    # ------------------------------------------------------------------
    # Sheet 2: 明引书目频次表 (Regex + LLM combined with explicit source label)
    # ------------------------------------------------------------------
    ws_refs = wb.create_sheet(title="明引书目频次表")
    ref_headers = [
        "序号",
        "明引条目",
        "提取来源",
        "条目类型",
        "正则频次",
        "LLM频次",
        "总计频次",
        "涉及锚点ID示例",
    ]
    ws_refs.append(ref_headers)
    for col_idx in range(1, len(ref_headers) + 1):
        cell = ws_refs.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align

    all_ref_keys = set(regex_counter.keys()) | set(llm_counter.keys())
    sorted_refs = sorted(
        all_ref_keys,
        key=lambda k: (-(regex_counter[k] + llm_counter[k]), k),
    )

    for rank, ref_item in enumerate(sorted_refs, start=1):
        r_cnt = regex_counter[ref_item]
        l_cnt = llm_counter[ref_item]
        total_cnt = r_cnt + l_cnt
        if r_cnt > 0 and l_cnt > 0:
            src_label = "正则 / LLM"
        elif l_cnt > 0:
            src_label = "LLM"
        else:
            src_label = "正则"

        kind_str = " / ".join(sorted(ref_kinds[ref_item]))
        sample_ids = ", ".join(ref_anchors[ref_item])
        ws_refs.append(
            [
                rank,
                _sanitize_excel_value(ref_item),
                src_label,
                kind_str,
                r_cnt,
                l_cnt,
                total_cnt,
                sample_ids,
            ]
        )
        for col_idx in range(1, len(ref_headers) + 1):
            cell = ws_refs.cell(row=rank + 1, column=col_idx)
            cell.font = body_font
            cell.alignment = wrap_top

    ws_refs.freeze_panes = "A2"
    ws_refs.auto_filter.ref = f"A1:H{max(1, len(sorted_refs) + 1)}"
    for col_idx, width in {1: 8, 2: 28, 3: 14, 4: 20, 5: 12, 6: 12, 7: 12, 8: 42}.items():
        ws_refs.column_dimensions[get_column_letter(col_idx)].width = width

    # ------------------------------------------------------------------
    # Sheet 3: 注解体例分布统计 (7 exegetical categories)
    # ------------------------------------------------------------------
    ws_style = wb.create_sheet(title="注解体例分布统计")
    style_headers = ["序号", "注解体例", "出现条数", "占已分析注文比例", "说明"]
    ws_style.append(style_headers)
    for col_idx in range(1, len(style_headers) + 1):
        cell = ws_style.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = header_align

    if analyzed_commentary_count == 0:
        ws_style.append(
            [
                "-",
                "尚未运行注解分析",
                0,
                "0.00%",
                "可通过 CLI --analyze 或本地交互界面第二步运行可选 Gemini 注解分析",
            ]
        )
        for col_idx in range(1, len(style_headers) + 1):
            cell = ws_style.cell(row=2, column=col_idx)
            cell.font = body_font
            cell.fill = notice_fill
            cell.alignment = wrap_top
    else:
        for rank, etype in enumerate(EXEGETICAL_TYPE_ORDER, start=1):
            cnt = exegetical_counter[etype]
            pct = (cnt / analyzed_commentary_count * 100.0) if analyzed_commentary_count else 0.0
            ws_style.append(
                [
                    rank,
                    etype,
                    cnt,
                    f"{pct:.2f}%",
                    "多选标签，单条注文可归属多个体例",
                ]
            )
            for col_idx in range(1, len(style_headers) + 1):
                cell = ws_style.cell(row=rank + 1, column=col_idx)
                cell.font = body_font
                cell.alignment = wrap_top

        summary_row = len(EXEGETICAL_TYPE_ORDER) + 2
        ws_style.append(
            [
                "汇总",
                "已分析注文总条数",
                analyzed_commentary_count,
                "100.00%",
                f"标签累计出现 {sum(exegetical_counter.values())} 次（含多选）",
            ]
        )
        for col_idx in range(1, len(style_headers) + 1):
            cell = ws_style.cell(row=summary_row, column=col_idx)
            cell.font = Font(name="Microsoft YaHei", bold=True, size=10)
            cell.fill = notice_fill
            cell.alignment = wrap_top

    ws_style.freeze_panes = "A2"
    ws_style.auto_filter.ref = f"A1:E{max(1, ws_style.max_row)}"
    for col_idx, width in {1: 10, 2: 24, 3: 14, 4: 20, 5: 48}.items():
        ws_style.column_dimensions[get_column_letter(col_idx)].width = width

    wb.save(path)


def export_all(result: SplitResult, output_root: str | Path = "output") -> Path:
    """Export all 5 standardized files to `output/<书名>/` and return the output directory."""
    book_dir = Path(output_root) / _safe_dir_name(result.book_name)
    book_dir.mkdir(parents=True, exist_ok=True)

    export_records_jsonl(result.records, book_dir / "records.jsonl")
    export_parallel_view_md(result, book_dir / "parallel_view.md")
    export_commentary_only_md(result, book_dir / "commentary_only.md")
    export_review_queue_md(result, book_dir / "review_queue.md")
    export_split_report_xlsx(result, book_dir / "split_report.xlsx")
    return book_dir


def read_exported_bytes(book_dir: str | Path) -> dict[str, bytes]:
    """Read all 5 exported files into an in-memory `{filename: bytes}` mapping for UI download buttons."""
    base = Path(book_dir)
    bundle: dict[str, bytes] = {}
    for fname in EXPORT_FILENAMES:
        fpath = base / fname
        if fpath.exists():
            bundle[fname] = fpath.read_bytes()
    return bundle
