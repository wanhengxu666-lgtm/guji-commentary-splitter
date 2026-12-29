"""Command-line entrypoint for guji-commentary-splitter (Phase 1 offline engine + optional Phase 2 Gemini analysis)."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from typing import Any, Optional, Sequence

from core.exporter import export_all
from core.normalizer import load_variants_map
from core.splitter import GujiCommentarySplitter

PROJECT_ROOT = Path(__file__).resolve().parent


def ensure_runtime_dirs(base_dir: Path = PROJECT_ROOT) -> tuple[Path, Path, Path]:
    """Ensure `input_texts/`, `output/`, and `state/` directories exist on startup."""
    input_dir = base_dir / "input_texts"
    output_dir = base_dir / "output"
    state_dir = base_dir / "state"
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    return input_dir, output_dir, state_dir


def load_config(config_path: Path) -> dict[str, Any]:
    """Load algorithm threshold and switch configuration from JSON."""
    if not config_path.exists():
        logging.warning("配置文件不存在，将使用内置默认参数: %s", config_path)
        return {}
    with config_path.open("r", encoding="utf-8-sig") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"config.json 必须是 JSON 对象: {config_path}")
    return data


def read_text_file(path: Path) -> str:
    """Read local UTF-8 / UTF-8-SIG text file (.txt or .md)."""
    if not path.exists():
        raise FileNotFoundError(f"输入文件不存在: {path}")
    if path.suffix.lower() not in (".txt", ".md"):
        logging.warning("输入文件扩展名不是 .txt 或 .md，仍按 UTF-8 文本尝试读取: %s", path)
    return path.read_text(encoding="utf-8-sig")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="guji-commentary-splitter",
        description="古籍 A/B 文本注疏分离引擎（Phase 1 纯离线确定性分离 + Phase 2 可选 Gemini 注解分析）",
    )
    parser.add_argument("--a", required=True, dest="a_path", help="A 文本路径（纯白文/原典底本，.txt/.md）")
    parser.add_argument("--b", required=True, dest="b_path", help="B 文本路径（带注疏本，.txt/.md）")
    parser.add_argument("--name", required=True, dest="book_name", help="典籍书名（用于输出目录与 anchor_id 前缀）")
    parser.add_argument(
        "--no-t2s",
        action="store_true",
        help="关闭繁简归一化（默认开启 OpenCC 繁转简）",
    )
    parser.add_argument(
        "--no-bracket-mask",
        action="store_true",
        help="关闭 B 文本平衡括号掩码（默认开启）",
    )
    parser.add_argument(
        "--min-anchor-len",
        type=int,
        default=None,
        help="覆盖 config.json 中的伪锚点最小保留字数（默认 3）",
    )
    parser.add_argument(
        "--variant-max-len",
        type=int,
        default=None,
        help="覆盖 config.json 中的异文最大字数阈值（默认 6）",
    )
    # Phase 2 optional Gemini analysis flags
    parser.add_argument(
        "--analyze",
        action="store_true",
        help="显式开启第二阶段 Gemini 离线注解体例与显性明引分析（默认关闭，需配置 .env）",
    )
    parser.add_argument(
        "--max-items",
        type=int,
        default=None,
        help="限制本次最多新增分析的未缓存注文条数（0 表示不限，仅配合 --analyze 生效）",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="覆盖 config.json 中的 Gemini 模型名称（仅配合 --analyze 生效）",
    )
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config.json"),
        help="配置文件路径（默认项目根目录 config.json）",
    )
    parser.add_argument(
        "--variants",
        default=str(PROJECT_ROOT / "variants_map.json"),
        help="异体字映射表路径（默认项目根目录 variants_map.json）",
    )
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "output"),
        help="输出根目录（默认项目根目录 output/）",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="[%(levelname)s] %(message)s",
    )
    _, _, state_dir = ensure_runtime_dirs(PROJECT_ROOT)

    parser = build_arg_parser()
    args = parser.parse_args(argv)

    config = load_config(Path(args.config))
    if args.no_t2s:
        config["t2s_enabled"] = False
    if args.no_bracket_mask:
        config["bracket_mask_enabled"] = False
    if args.min_anchor_len is not None:
        if args.min_anchor_len < 1:
            parser.error("--min-anchor-len 必须为正整数")
        config["min_anchor_len"] = args.min_anchor_len
    if args.variant_max_len is not None:
        if args.variant_max_len < 1:
            parser.error("--variant-max-len 必须为正整数")
        config["variant_max_len"] = args.variant_max_len
    if args.max_items is not None and args.max_items < 0:
        parser.error("--max-items 必须为非负整数（0 表示不限）")

    # If --analyze is explicitly requested, check .env / GEMINI_API_KEY upfront with graceful exit.
    if args.analyze:
        from core.analyzer import check_api_key_status

        ok, _, msg = check_api_key_status(PROJECT_ROOT / ".env")
        if not ok:
            print(f"[错误] 无法启动第二阶段分析：{msg}", file=sys.stderr)
            print(
                "提示：若仅需运行第一阶段纯离线注疏分离，请移除 --analyze 参数重试。",
                file=sys.stderr,
            )
            return 2

    variants_map = load_variants_map(Path(args.variants))
    raw_a = read_text_file(Path(args.a_path))
    raw_b = read_text_file(Path(args.b_path))

    splitter = GujiCommentarySplitter(config=config, variants_map=variants_map)
    result = splitter.split(raw_a=raw_a, raw_b=raw_b, book_name=args.book_name)

    analysis_summary = None
    if args.analyze:
        from core.analyzer import (
            CommentaryAnalyzer,
            DEFAULT_BATCH_SIZE,
            DEFAULT_LLM_MODEL,
            DEFAULT_MAX_ITEMS,
            DEFAULT_MAX_RETRIES,
            MissingApiKeyError,
        )

        llm_cfg = config.get("llm") or {}
        model_name = args.model or llm_cfg.get("model") or DEFAULT_LLM_MODEL
        batch_size = int(llm_cfg.get("batch_size", DEFAULT_BATCH_SIZE))
        max_retries = int(llm_cfg.get("max_retries", DEFAULT_MAX_RETRIES))
        max_items = (
            args.max_items
            if args.max_items is not None
            else int(llm_cfg.get("default_max_items", DEFAULT_MAX_ITEMS))
        )

        analyzer = CommentaryAnalyzer(
            model_name=model_name,
            batch_size=batch_size,
            max_retries=max_retries,
            env_path=PROJECT_ROOT / ".env",
            state_dir=state_dir,
        )
        try:
            analysis_summary = analyzer.analyze_result(result, max_items=max_items)
        except MissingApiKeyError as exc:
            print(f"[错误] 无法启动第二阶段分析：{exc}", file=sys.stderr)
            return 2

    output_dir = export_all(result, output_root=Path(args.output_dir))
    stats = result.stats

    print("=" * 60)
    print(f"古籍注疏分离完成：《{result.book_name}》")
    print("-" * 60)
    print(f"总记录数        : {stats['total_records']}")
    print(f"注文数          : {stats['commentary_count']}")
    print(f"异文数          : {stats['variant_count']}")
    print(
        f"序跋数          : {stats['front_back_count']} "
        f"(篇首 {stats['front_matter_count']} / 篇末 {stats['back_matter_count']})"
    )
    print(f"低置信度未对齐数: {stats['unaligned_review_count']}")
    print(f"待复核数        : {stats['needs_review_count']}")
    print(
        f"A 正文覆盖率    : {stats['a_coverage_pct']:.2f}% "
        f"({stats['matched_a_chars']}/{stats['total_a_chars']} 字)"
    )
    if stats["used_lis"]:
        print(f"长文本 LIS 锚点 : 已启用（{stats['lis_anchor_count']} 个全局强锚点）")
    if stats["bracket_warning_count"] > 0:
        print(f"括号防吞书告警  : {stats['bracket_warning_count']} 处（已自动退化为普通文本）")
    if analysis_summary is not None:
        print("-" * 60)
        print(f"阶段二模型      : {analysis_summary.model_name}")
        print(f"缓存命中数      : {analysis_summary.cache_hits}")
        print(f"本次新增分析数  : {analysis_summary.newly_analyzed}")
        if analysis_summary.skipped_by_limit > 0:
            print(f"上限跳过未分析  : {analysis_summary.skipped_by_limit}")
        print(f"字面护栏拦截数  : {analysis_summary.hallucination_filtered}")
        if analysis_summary.failed_items > 0:
            print(f"失败跳过条数    : {analysis_summary.failed_items}")
        print(f"断点缓存路径    : {analysis_summary.cache_path.resolve()}")
    print(f"输出目录        : {output_dir.resolve()}")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
