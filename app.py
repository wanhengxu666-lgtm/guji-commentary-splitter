"""Local Streamlit workbench for guji-commentary-splitter (Phase 1 offline split + Phase 2 optional Gemini analysis)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Optional

import streamlit as st

from core.analyzer import (
    CommentaryAnalyzer,
    DEFAULT_BATCH_SIZE,
    DEFAULT_LLM_MODEL,
    DEFAULT_MAX_RETRIES,
    EXEGETICAL_TYPE_ENUM,
    MissingApiKeyError,
    check_api_key_status,
    inspect_analysis_plan,
)
from core.exporter import EXPORT_FILENAMES, export_all, read_exported_bytes
from core.normalizer import load_variants_map
from core.splitter import GujiCommentarySplitter, SplitResult

PROJECT_ROOT = Path(__file__).resolve().parent
INPUT_DIR = PROJECT_ROOT / "input_texts"
OUTPUT_DIR = PROJECT_ROOT / "output"
STATE_DIR = PROJECT_ROOT / "state"
CONFIG_PATH = PROJECT_ROOT / "config.json"
VARIANTS_PATH = PROJECT_ROOT / "variants_map.json"
ENV_PATH = PROJECT_ROOT / ".env"

RECORD_TYPE_LABELS: dict[str, str] = {
    "commentary": "真注文 (commentary)",
    "variant": "疑似异文/OCR (variant)",
    "unaligned_review": "低置信度待复核 (unaligned_review)",
    "front_matter": "篇首序跋 (front_matter)",
    "back_matter": "篇末跋文 (back_matter)",
}

DOWNLOAD_META: dict[str, tuple[str, str]] = {
    "records.jsonl": ("records.jsonl（结构化记录）", "application/x-ndjson"),
    "parallel_view.md": ("parallel_view.md（正文注文对照）", "text/markdown"),
    "commentary_only.md": ("commentary_only.md（纯注文汇总）", "text/markdown"),
    "review_queue.md": ("review_queue.md（人工复核清单）", "text/markdown"),
    "split_report.xlsx": (
        "split_report.xlsx（三表 Excel 报告）",
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    ),
}

# Ensure runtime directories exist on startup.
INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)


def _load_project_config() -> dict[str, Any]:
    if not CONFIG_PATH.exists():
        return {}
    try:
        return json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError):
        return {}


def _list_input_files() -> list[Path]:
    files = [
        p
        for p in INPUT_DIR.iterdir()
        if p.is_file() and p.suffix.lower() in (".txt", ".md")
    ]
    return sorted(files, key=lambda p: p.name.lower())


def _decode_bytes(raw: bytes) -> str:
    return raw.decode("utf-8-sig")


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


st.set_page_config(
    page_title="古籍注疏分离与分析工作台",
    page_icon=":material/menu_book:",
    layout="wide",
)

# Initialize persistent session_state keys cleanly in one place.
if "split_result" not in st.session_state:
    st.session_state["split_result"] = None
if "export_bytes" not in st.session_state:
    st.session_state["export_bytes"] = {}
if "export_dir" not in st.session_state:
    st.session_state["export_dir"] = ""
if "last_analysis_summary" not in st.session_state:
    st.session_state["last_analysis_summary"] = None

base_config = _load_project_config()
llm_config = base_config.get("llm") or {}
configured_model = str(llm_config.get("model") or DEFAULT_LLM_MODEL)
configured_batch_size = int(llm_config.get("batch_size", DEFAULT_BATCH_SIZE))
configured_max_retries = int(llm_config.get("max_retries", DEFAULT_MAX_RETRIES))

# ==============================================================================
# Sidebar: Input Source, Phase 1 Split Settings, Phase 2 Analysis Settings
# ==============================================================================
with st.sidebar:
    st.header("参数与文件配置")

    input_mode = st.segmented_control(
        "输入文本来源",
        options=["上传本地文件", "从 input_texts/ 选择"],
        default="上传本地文件",
        key="input_mode_selector",
    )

    raw_a_text: Optional[str] = None
    raw_b_text: Optional[str] = None
    input_ready = False

    if input_mode == "从 input_texts/ 选择":
        local_files = _list_input_files()
        if not local_files:
            st.info(
                "当前 `input_texts/` 目录暂无 `.txt` 或 `.md` 文件，请放入文本或切换为「上传本地文件」。",
                title="目录为空",
            )
        else:
            file_names = [p.name for p in local_files]
            file_map = {p.name: p for p in local_files}
            sel_a = st.selectbox("选择 A 文本（纯白文底本）", file_names, key="local_a_select")
            sel_b = st.selectbox(
                "选择 B 文本（带注疏本）",
                file_names,
                index=min(1, len(file_names) - 1),
                key="local_b_select",
            )
            if sel_a and sel_b:
                raw_a_text = file_map[sel_a].read_text(encoding="utf-8-sig")
                raw_b_text = file_map[sel_b].read_text(encoding="utf-8-sig")
                input_ready = True
    else:
        up_a = st.file_uploader(
            "上传 A 文本（纯白文底本，.txt / .md）",
            type=["txt", "md"],
            key="upload_a_file",
        )
        up_b = st.file_uploader(
            "上传 B 文本（带注疏本，.txt / .md）",
            type=["txt", "md"],
            key="upload_b_file",
        )
        if up_a is not None and up_b is not None:
            try:
                raw_a_text = _decode_bytes(up_a.getvalue())
                raw_b_text = _decode_bytes(up_b.getvalue())
                input_ready = True
            except UnicodeDecodeError:
                st.error("上传文件编码不是 UTF-8 / UTF-8-SIG，请转换编码后重试。")

    book_name = st.text_input(
        "书名 / 项目名",
        value="古籍注疏示例",
        help="用于输出目录 output/<书名>/、anchor_id 前缀与断点缓存文件名。",
        key="book_name_input",
    )

    st.divider()
    st.subheader("阶段一：离线分离参数")
    opt_t2s = st.toggle(
        "开启繁简归一化（OpenCC t2s）",
        value=bool(base_config.get("t2s_enabled", True)),
        key="opt_t2s_toggle",
    )
    opt_bracket_mask = st.toggle(
        "开启平衡括号掩码（防吞书）",
        value=bool(base_config.get("bracket_mask_enabled", True)),
        key="opt_bracket_mask_toggle",
    )
    opt_min_anchor_len = int(
        st.number_input(
            "伪锚点最小保留字数（min_anchor_len）",
            min_value=1,
            max_value=20,
            value=int(base_config.get("min_anchor_len", 3)),
            step=1,
            key="opt_min_anchor_len_num",
        )
    )
    opt_variant_max_len = int(
        st.number_input(
            "异文最大字数阈值（variant_max_len）",
            min_value=1,
            max_value=30,
            value=int(base_config.get("variant_max_len", 6)),
            step=1,
            key="opt_variant_max_len_num",
        )
    )

    st.divider()
    st.subheader("阶段二：可选 Gemini 分析参数")
    opt_max_items = int(
        st.number_input(
            "试跑条数上限（0 表示全量分析）",
            min_value=0,
            max_value=10000,
            value=10,
            step=5,
            help="默认 10 条，便于先小样本验收效果；改为 0 则分析全部未缓存注文。",
            key="opt_max_items_num",
        )
    )
    st.text_input(
        "当前分析模型（来自 config.json）",
        value=configured_model,
        disabled=True,
        key="display_llm_model",
    )

# ==============================================================================
# Main Header & Step 1: Offline Deterministic A/B Splitting
# ==============================================================================
st.title("古籍注疏分离与注解体例分析工作台")
st.caption(
    "第一阶段 100% 纯离线确定性对齐分离（零 API 依赖）；第二阶段提供可选 Gemini 注解体例与显性明引字面分析。"
)

with st.container(border=True):
    st.subheader("第一步：运行离线 A/B 分离")
    st.write(
        "依据左侧所选的 A 文本（纯白文底本）与 B 文本（带注疏本），执行无损归一化、平衡括号掩码与两级确定性对齐。"
    )
    run_split_clicked = st.button(
        "运行离线 A/B 分离",
        type="primary",
        icon=":material/call_split:",
        disabled=not (input_ready and bool(book_name.strip())),
        key="btn_run_split",
    )
    if not input_ready:
        st.caption("请先在左侧边栏上传或选择 A / B 两个 UTF-8 文本文件（.txt 或 .md）。")

    if run_split_clicked and raw_a_text is not None and raw_b_text is not None:
        run_cfg = dict(base_config)
        run_cfg["t2s_enabled"] = opt_t2s
        run_cfg["bracket_mask_enabled"] = opt_bracket_mask
        run_cfg["min_anchor_len"] = opt_min_anchor_len
        run_cfg["variant_max_len"] = opt_variant_max_len

        with st.spinner("正在执行纯离线确定性注疏分离并导出五件套……"):
            variants_map = load_variants_map(VARIANTS_PATH)
            splitter = GujiCommentarySplitter(config=run_cfg, variants_map=variants_map)
            split_result = splitter.split(
                raw_a=raw_a_text,
                raw_b=raw_b_text,
                book_name=book_name.strip(),
            )
            out_dir = export_all(split_result, output_root=OUTPUT_DIR)
            export_bundle = read_exported_bytes(out_dir)

        st.session_state["split_result"] = split_result
        st.session_state["export_dir"] = str(out_dir.resolve())
        st.session_state["export_bytes"] = export_bundle
        st.session_state["last_analysis_summary"] = None
        st.success(
            f"离线分离完成！共生成 {split_result.stats['total_records']} 条记录，已导出至 `{out_dir.resolve()}`。",
            title="第一步完成",
        )

result: Optional[SplitResult] = st.session_state.get("split_result")

if result is None:
    st.info(
        "尚未运行离线分离。请在左侧选择或上传 A / B 文本后，点击「运行离线 A/B 分离」。",
        title="等待运行",
    )
    st.stop()

# ==============================================================================
# Top KPI Metric Cards
# ==============================================================================
stats = result.stats
st.subheader(f"分离统计概览：《{result.book_name}》")
with st.grid(3):
    st.metric("总记录数", f"{stats['total_records']}", border=True, height="stretch")
    st.metric("真注文数", f"{stats['commentary_count']}", border=True, height="stretch")
    st.metric("疑似异文数", f"{stats['variant_count']}", border=True, height="stretch")
    st.metric(
        "序跋数",
        f"{stats['front_back_count']}（首 {stats['front_matter_count']} / 末 {stats['back_matter_count']}）",
        border=True,
        height="stretch",
    )
    st.metric("待复核数", f"{stats['needs_review_count']}", border=True, height="stretch")
    st.metric(
        "A 正文覆盖率",
        f"{stats['a_coverage_pct']:.2f}%",
        border=True,
        height="stretch",
    )

if result.bracket_warnings:
    with st.expander(f"括号防吞书告警（{len(result.bracket_warnings)} 条）", expanded=False):
        for warn in result.bracket_warnings:
            st.write(f"- {warn}")

# ==============================================================================
# Step 2: Optional Gemini Exegetical & Explicit Reference Analysis
# ==============================================================================
with st.container(border=True):
    st.subheader("第二步：运行可选 Gemini 注解分析")
    plan = inspect_analysis_plan(
        records=result.records,
        book_name=result.book_name,
        model_name=configured_model,
        max_items=opt_max_items,
        state_dir=STATE_DIR,
    )

    with st.grid(3):
        st.metric("待分析注文总数", f"{plan.total_commentary}", border=True, height="stretch")
        st.metric("已命中缓存数", f"{plan.cached_count}", border=True, height="stretch")
        st.metric("本次预计新增调用条数", f"{plan.planned_new_calls}", border=True, height="stretch")

    api_ok, api_code, api_msg = check_api_key_status(ENV_PATH)
    if not api_ok:
        st.warning(
            f"{api_msg}\n\n"
            "配置步骤：打开项目根目录的 `.env`（若不存在请复制 `.env.example` 重命名为 `.env`），"
            "在 `GEMINI_API_KEY=` 后填入您的真实密钥并按 `Ctrl+S` 保存，然后刷新页面即可启用。",
            title="未检测到有效的 GEMINI_API_KEY（离线分离与下载不受影响）",
        )

    analyze_disabled = (not api_ok and plan.planned_new_calls > 0) or (plan.total_commentary == 0)
    if not api_ok:
        analyze_disabled = True

    run_analyze_clicked = st.button(
        "运行可选 Gemini 注解分析",
        type="primary",
        icon=":material/auto_awesome:",
        disabled=analyze_disabled,
        key="btn_run_analyze",
    )

    if run_analyze_clicked:
        progress_bar = st.progress(0.0, text="正在准备调用 Gemini 注解分析……")
        analyzer = CommentaryAnalyzer(
            model_name=configured_model,
            batch_size=configured_batch_size,
            max_retries=configured_max_retries,
            env_path=ENV_PATH,
            state_dir=STATE_DIR,
        )

        def _on_progress(done: int, total: int, status_text: str) -> None:
            ratio = (done / total) if total > 0 else 1.0
            progress_bar.progress(min(1.0, max(0.0, ratio)), text=status_text)

        try:
            summary = analyzer.analyze_result(
                result,
                max_items=opt_max_items,
                progress_callback=_on_progress,
            )
            progress_bar.progress(1.0, text="分析完成，正在回写导出五件套……")
            out_dir = export_all(result, output_root=OUTPUT_DIR)
            st.session_state["split_result"] = result
            st.session_state["export_dir"] = str(out_dir.resolve())
            st.session_state["export_bytes"] = read_exported_bytes(out_dir)
            st.session_state["last_analysis_summary"] = summary
            st.success(
                f"阶段二分析完成！缓存命中 {summary.cache_hits} 条，本次新增分析 {summary.newly_analyzed} 条，"
                f"字面护栏拦截 {summary.hallucination_filtered} 项，失败跳过 {summary.failed_items} 条。"
                "已同步回写 `records.jsonl`、`parallel_view.md` 与 3 工作表 `split_report.xlsx`。",
                title="第二步完成",
            )
            if summary.errors:
                with st.expander(f"分析失败跳过明细（{len(summary.errors)} 条）", expanded=False):
                    for err in summary.errors:
                        st.write(f"- {err}")
        except MissingApiKeyError as exc:
            st.error(str(exc), title="API Key 配置缺失")
        except Exception as exc:
            st.error(f"分析过程发生异常：{exc}", title="分析异常")

    prev_summary = st.session_state.get("last_analysis_summary")
    if prev_summary is not None and not run_analyze_clicked:
        st.caption(
            f"最近一次分析（模型 `{prev_summary.model_name}`）："
            f"缓存命中 {prev_summary.cache_hits} 条 / 新增 {prev_summary.newly_analyzed} 条 / "
            f"护栏拦截 {prev_summary.hallucination_filtered} 项 / 缓存文件 `{prev_summary.cache_path.name}`"
        )

# ==============================================================================
# One-Click Download Bar (All 5 Standardized Exports from session_state)
# ==============================================================================
with st.container(border=True):
    st.subheader("标准化结果一键下载")
    if st.session_state.get("export_dir"):
        st.caption(f"本地已同步写入目录：`{st.session_state['export_dir']}`")
    export_bytes: dict[str, bytes] = st.session_state.get("export_bytes") or {}
    with st.container(horizontal=True):
        for fname in EXPORT_FILENAMES:
            label, mime = DOWNLOAD_META[fname]
            file_data = export_bytes.get(fname, b"")
            st.download_button(
                label=label,
                data=file_data,
                file_name=f"{result.book_name}_{fname}",
                mime=mime,
                icon=":material/download:",
                disabled=not bool(file_data),
                key=f"dl_btn_{fname}",
            )

# ==============================================================================
# Multi-dimensional Filter & Parallel Preview
# ==============================================================================
with st.container(border=True):
    st.subheader("多维筛选与正文注文对照预览")

    present_types = list(dict.fromkeys(r["record_type"] for r in result.records))
    filter_col1, filter_col2, filter_col3 = st.columns([2, 1.5, 2], vertical_alignment="bottom")

    with filter_col1:
        selected_types = st.multiselect(
            "按记录类别筛选（record_type）",
            options=present_types,
            default=present_types,
            format_func=lambda t: RECORD_TYPE_LABELS.get(t, t),
            key="filter_record_types",
        )
    with filter_col2:
        review_filter = st.segmented_control(
            "按复核状态筛选",
            options=["全部", "仅待复核", "无需复核"],
            default="全部",
            key="filter_needs_review",
        )
    with filter_col3:
        style_options = list(EXEGETICAL_TYPE_ENUM) + ["尚未分析"]
        selected_styles = st.multiselect(
            "按注解体例筛选（阶段二）",
            options=style_options,
            default=[],
            placeholder="留空表示不限注解体例",
            key="filter_exegetical_styles",
        )

    search_kw = st.text_input(
        "关键词检索（匹配锚点句、注文、异文或思路摘要）",
        value="",
        placeholder="输入书名、词条或关键字，例如：說文、正義曰……",
        key="filter_keyword",
    ).strip()

    filtered_records: list[dict[str, Any]] = []
    for rec in result.records:
        if selected_types and rec["record_type"] not in selected_types:
            continue
        if review_filter == "仅待复核" and not rec.get("needs_review"):
            continue
        if review_filter == "无需复核" and rec.get("needs_review"):
            continue
        if selected_styles:
            rec_styles = rec.get("exegetical_types") or []
            matched_style = False
            if "尚未分析" in selected_styles and not rec_styles:
                matched_style = True
            if any(s in rec_styles for s in selected_styles if s != "尚未分析"):
                matched_style = True
            if not matched_style:
                continue
        if search_kw:
            haystack = "\n".join(
                [
                    rec.get("anchor_id", ""),
                    rec.get("anchor_sentence", ""),
                    rec.get("commentary_text", ""),
                    rec.get("a_variant_text", ""),
                    rec.get("exegetical_summary", ""),
                ]
            )
            if search_kw not in haystack:
                continue
        filtered_records.append(rec)

    page_size = 20
    total_filtered = len(filtered_records)
    total_pages = max(1, math.ceil(total_filtered / page_size))

    info_col, page_col = st.columns([3, 1], vertical_alignment="bottom")
    with info_col:
        st.caption(f"当前筛选命中 **{total_filtered}** 条记录（共 {len(result.records)} 条）。")
    with page_col:
        current_page = int(
            st.number_input(
                f"页码（共 {total_pages} 页）",
                min_value=1,
                max_value=total_pages,
                value=1,
                step=1,
                key="preview_page_num",
            )
        )

    start_idx = (current_page - 1) * page_size
    page_items = filtered_records[start_idx : start_idx + page_size]

    if not page_items:
        st.info("当前筛选条件下暂无匹配记录。")
    else:
        for rec in page_items:
            rtype = rec["record_type"]
            type_label = RECORD_TYPE_LABELS.get(rtype, rtype)
            prov_str = _format_provenance(rec.get("provenance") or {})
            review_tag = " · 待复核" if rec.get("needs_review") else ""

            with st.card(
                f"[{rec['anchor_id']}] {type_label}{review_tag}",
                caption=prov_str,
            ):
                if rec.get("needs_review") and rec.get("review_reason"):
                    st.warning(f"复核原因：{rec['review_reason']}")

                left_col, right_col = st.columns(2)
                with left_col:
                    st.markdown("**原典锚点句**")
                    st.write(rec.get("anchor_sentence") or "（无绑定正文锚点，如序跋）")
                    if rec.get("a_variant_text"):
                        st.markdown("**A 侧底本异文 / 未对齐段**")
                        st.code(rec["a_variant_text"], language=None)
                with right_col:
                    st.markdown("**B 侧注文 / 对应文本（无损还原）**")
                    st.write(rec.get("commentary_text") or "（空）")
                    if rec.get("explicit_refs_regex"):
                        st.caption("离线正则明引：" + "、".join(rec["explicit_refs_regex"]))

                if rec.get("exegetical_types") or rec.get("exegetical_summary") or rec.get("explicit_refs_llm"):
                    st.divider()
                    if rec.get("exegetical_types"):
                        st.markdown(
                            "**注解体例**："
                            + " ".join(f":blue-badge[{t}]" for t in rec["exegetical_types"])
                        )
                    if rec.get("exegetical_summary"):
                        st.markdown(f"**注解思路摘要**：{rec['exegetical_summary']}")
                    if rec.get("explicit_refs_llm"):
                        refs_desc = "；".join(
                            f"{item.get('source', '')}（{item.get('ref_type', '')}：「{item.get('verbatim_span', '')}」）"
                            for item in rec["explicit_refs_llm"]
                            if isinstance(item, dict)
                        )
                        if refs_desc:
                            st.caption(f"LLM 显性明引（字面已校验，未外部核校）：{refs_desc}")
