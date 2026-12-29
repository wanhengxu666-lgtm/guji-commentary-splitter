"""Phase 2 mock unit tests for core/analyzer.py, upgraded 3-sheet exports, CLI --analyze, and Streamlit app.py."""

from __future__ import annotations

from contextlib import redirect_stderr
import io
import json
from pathlib import Path
import tempfile
import unittest

from openpyxl import load_workbook
from streamlit.testing.v1 import AppTest

from core.analyzer import (
    CommentaryAnalyzer,
    EXEGETICAL_TYPE_ENUM,
    check_api_key_status,
    compute_analysis_cache_key,
    inspect_analysis_plan,
)
from core.exporter import RECORD_SCHEMA_KEYS, export_all
from core.splitter import SplitResult
import main as cli_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _make_sample_record(
    anchor_id: str,
    anchor_sentence: str,
    commentary_text: str,
    record_type: str = "commentary",
    explicit_refs_regex: list[str] | None = None,
) -> dict:
    return {
        "anchor_id": anchor_id,
        "provenance": {
            "pdf_page_start": 12,
            "pdf_page_end": 12,
            "header": "卷五",
            "orig_page": "五下",
        },
        "record_type": record_type,
        "anchor_sentence": anchor_sentence,
        "matched_a_segment": anchor_sentence,
        "commentary_text": commentary_text,
        "a_variant_text": "",
        "needs_review": False,
        "review_reason": "",
        "explicit_refs_regex": list(explicit_refs_regex or []),
        "explicit_refs_llm": [],
        "exegetical_types": [],
        "exegetical_summary": "",
        "verified_sources": [],
        "verification_status": "unverified_external",
    }


class TestPhase2Analyzer(unittest.TestCase):
    """Mock-only Phase 2 unit tests (zero real Gemini API calls)."""

    def test_01_content_hash_cache_hit_and_invalidation(self) -> None:
        """验证 1：内容哈希缓存命中与内容变更重算（与 anchor_id 无关）."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dir = Path(tmp_dir) / "state"
            call_counter = {"count": 0}

            def mock_call(prompt: str, schema: dict) -> str:
                call_counter["count"] += 1
                if "items" in schema.get("properties", {}):
                    return json.dumps(
                        {
                            "items": [
                                {
                                    "item_index": 0,
                                    "explicit_refs_llm": [
                                        {
                                            "source": "《說文》",
                                            "ref_type": "明引书名",
                                            "verbatim_span": "《說文》",
                                        }
                                    ],
                                    "exegetical_types": ["词义疏通"],
                                    "exegetical_summary": "引《說文》疏通字义。",
                                }
                            ]
                        },
                        ensure_ascii=False,
                    )
                return json.dumps(
                    {
                        "explicit_refs_llm": [
                            {
                                "source": "《說文》",
                                "ref_type": "明引书名",
                                "verbatim_span": "《說文》",
                            }
                        ],
                        "exegetical_types": ["词义疏通"],
                        "exegetical_summary": "引《說文》疏通字义。",
                    },
                    ensure_ascii=False,
                )

            analyzer = CommentaryAnalyzer(
                model_name="gemini-helium",
                batch_size=10,
                state_dir=state_dir,
                sleep_fn=lambda _: None,
                call_fn=mock_call,
            )

            # 首次运行：未命中缓存，触发 1 次调用并立即落盘
            recs_run1 = [
                _make_sample_record(
                    "book_0001",
                    "學而時習之。",
                    "注云：《說文》曰習數飛也。",
                    explicit_refs_regex=["注云", "《說文》"],
                ),
                # 非 commentary 记录不应触发调用
                _make_sample_record(
                    "book_0002",
                    "",
                    "序言：本書凡例。",
                    record_type="front_matter",
                ),
            ]
            summary1 = analyzer.analyze_records(recs_run1, book_name="cache_test")
            self.assertEqual(call_counter["count"], 1)
            self.assertEqual(summary1.newly_analyzed, 1)
            self.assertEqual(summary1.cache_hits, 0)
            self.assertTrue(summary1.cache_path.exists())

            # 第二次运行：文本完全相同，即便 anchor_id 改变（模拟用户调整分离阈值），仍应命中缓存
            recs_run2 = [
                _make_sample_record(
                    "book_9999",
                    "學而時習之。",
                    "注云：《說文》曰習數飛也。",
                )
            ]
            plan2 = inspect_analysis_plan(
                recs_run2,
                book_name="cache_test",
                model_name="gemini-helium",
                state_dir=state_dir,
            )
            self.assertEqual(plan2.cached_count, 1)
            self.assertEqual(plan2.planned_new_calls, 0)

            summary2 = analyzer.analyze_records(recs_run2, book_name="cache_test")
            self.assertEqual(call_counter["count"], 1, "相同内容命中缓存时不得重复调用模型")
            self.assertEqual(summary2.cache_hits, 1)
            self.assertEqual(summary2.newly_analyzed, 0)
            self.assertEqual(recs_run2[0]["exegetical_types"], ["词义疏通"])

            # 第三次运行：anchor_id 保持 book_0001 不变，但修改了注文内容 -> 必须重新计算
            recs_run3 = [
                _make_sample_record(
                    "book_0001",
                    "學而時習之。",
                    "注云：《說文》曰習數飛也，又訓重習。",
                )
            ]
            k1 = compute_analysis_cache_key("學而時習之。", "注云：《說文》曰習數飛也。", "gemini-helium")
            k3 = compute_analysis_cache_key(
                "學而時習之。", "注云：《說文》曰習數飛也，又訓重習。", "gemini-helium"
            )
            self.assertNotEqual(k1, k3)

            summary3 = analyzer.analyze_records(recs_run3, book_name="cache_test")
            self.assertEqual(call_counter["count"], 2, "注文内容修改后即使 anchor_id 不变也必须触发重算")
            self.assertEqual(summary3.cache_hits, 0)
            self.assertEqual(summary3.newly_analyzed, 1)

    def test_02_literal_guardrail_filters_hallucinated_verbatim_span(self) -> None:
        """验证 2：字面校验护栏拦截模型编造的不在注文原文中的 verbatim_span."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dir = Path(tmp_dir) / "state"

            def hallucinating_call(prompt: str, schema: dict) -> str:
                return json.dumps(
                    {
                        "explicit_refs_llm": [
                            {
                                "source": "《說文》",
                                "ref_type": "明引书名",
                                "verbatim_span": "《說文》云學覺悟也",
                            },
                            {
                                # 编造的暗引：注文中根本没有《漢書藝文志》
                                "source": "《漢書·藝文志》",
                                "ref_type": "引史",
                                "verbatim_span": "漢書藝文志所載",
                            },
                        ],
                        "exegetical_types": ["词义疏通", "杜撰非法体例"],
                        "exegetical_summary": "引《說文》释学字之义。",
                    },
                    ensure_ascii=False,
                )

            analyzer = CommentaryAnalyzer(
                model_name="gemini-helium",
                batch_size=10,
                state_dir=state_dir,
                sleep_fn=lambda _: None,
                call_fn=hallucinating_call,
            )

            recs = [
                _make_sample_record(
                    "book_0001",
                    "學而時習之。",
                    "注云：《說文》云：學，覺悟也。",
                )
            ]
            with self.assertLogs("core.analyzer", level="WARNING") as log_ctx:
                summary = analyzer.analyze_records(recs, book_name="guardrail_test")

            self.assertEqual(summary.hallucination_filtered, 1)
            self.assertTrue(
                any("字面校验护栏拦截" in msg for msg in log_ctx.output),
                f"未在日志中记录护栏拦截: {log_ctx.output}",
            )
            self.assertEqual(len(recs[0]["explicit_refs_llm"]), 1)
            self.assertEqual(recs[0]["explicit_refs_llm"][0]["source"], "《說文》")
            # 非法体例枚举值必须被过滤
            self.assertEqual(recs[0]["exegetical_types"], ["词义疏通"])
            for t in recs[0]["exegetical_types"]:
                self.assertIn(t, EXEGETICAL_TYPE_ENUM)

    def test_03_verification_status_and_verified_sources_hard_locked(self) -> None:
        """验证 3：强制锁定 verification_status == 'unverified_external' 且 verified_sources == []."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dir = Path(tmp_dir) / "state"

            def tampered_call(prompt: str, schema: dict) -> str:
                return json.dumps(
                    {
                        "explicit_refs_llm": [],
                        "exegetical_types": ["音训"],
                        "exegetical_summary": "注出字音。",
                        "verified_sources": ["《四库全书》已核验"],
                        "verification_status": "verified",
                    },
                    ensure_ascii=False,
                )

            analyzer = CommentaryAnalyzer(
                model_name="gemini-helium",
                batch_size=10,
                state_dir=state_dir,
                sleep_fn=lambda _: None,
                call_fn=tampered_call,
            )

            recs = [
                _make_sample_record("book_0001", "不亦說乎？", "說，音悅。"),
            ]
            # 即使输入记录此前被外部篡改，分析后也必须强制锁定
            recs[0]["verified_sources"] = ["external_fake"]
            recs[0]["verification_status"] = "verified_external"

            analyzer.analyze_records(recs, book_name="lock_test")
            self.assertEqual(recs[0]["verified_sources"], [])
            self.assertEqual(recs[0]["verification_status"], "unverified_external")

    def test_04_batch_json_corruption_degrades_to_single_item_without_crash(self) -> None:
        """验证 4：批次 JSON 损坏时自动降级为逐条重试，单条仍失败则跳过且不中断整书."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            state_dir = Path(tmp_dir) / "state"
            calls: list[str] = []

            def flaky_call(prompt: str, schema: dict) -> str:
                is_batch = "items" in schema.get("properties", {})
                calls.append("batch" if is_batch else "single")
                if is_batch:
                    # 模拟批次返回截断/损坏的非法 JSON
                    return '{"items": [BROKEN_JSON'
                # 逐条降级时：第 2 条故意永久失败，第 1 条与第 3 条成功
                if "故意触发单条失败" in prompt:
                    return "NOT_VALID_JSON_AT_ALL"
                if "音悅" in prompt:
                    return json.dumps(
                        {
                            "explicit_refs_llm": [],
                            "exegetical_types": ["音训"],
                            "exegetical_summary": "标明通假读音。",
                        },
                        ensure_ascii=False,
                    )
                return json.dumps(
                    {
                        "explicit_refs_llm": [
                            {
                                "source": "《史記》",
                                "ref_type": "引史",
                                "verbatim_span": "《史記》",
                            }
                        ],
                        "exegetical_types": ["史实考证"],
                        "exegetical_summary": "引《史記》考证年代。",
                    },
                    ensure_ascii=False,
                )

            analyzer = CommentaryAnalyzer(
                model_name="gemini-helium",
                batch_size=3,
                max_retries=2,
                state_dir=state_dir,
                sleep_fn=lambda _: None,
                call_fn=flaky_call,
            )

            recs = [
                _make_sample_record("b_0001", "不亦說乎？", "說，音悅。"),
                _make_sample_record("b_0002", "有朋自遠方來。", "故意触发单条失败之注文。"),
                _make_sample_record("b_0003", "人不知而不慍。", "按：《史記》記孔子事甚詳。"),
            ]

            summary = analyzer.analyze_records(recs, book_name="fallback_test")
            self.assertEqual(summary.batch_fallbacks, 1)
            self.assertEqual(summary.newly_analyzed, 2)
            self.assertEqual(summary.failed_items, 1)
            self.assertEqual(len(summary.errors), 1)
            self.assertEqual(calls[0], "batch")
            self.assertEqual(calls[1:], ["single", "single", "single"])

            # 第 1、3 条成功写入，第 2 条安全跳过且保留默认锁定状态
            self.assertEqual(recs[0]["exegetical_types"], ["音训"])
            self.assertEqual(recs[1]["exegetical_types"], [])
            self.assertEqual(recs[1]["verification_status"], "unverified_external")
            self.assertEqual(recs[2]["exegetical_types"], ["史实考证"])
            self.assertEqual(recs[2]["explicit_refs_llm"][0]["source"], "《史記》")

    def test_05_retry_backoff_on_429_and_three_sheet_export_sync(self) -> None:
        """补充验证：429 指数退避重试 + 回写 records.jsonl / parallel_view.md / 3 表 Excel."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            state_dir = tmp_path / "state"
            out_root = tmp_path / "output"
            sleeps: list[float] = []
            attempts = {"n": 0}

            def rate_limited_call(prompt: str, schema: dict) -> str:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise RuntimeError("HTTP 429 RESOURCE_EXHAUSTED: rate limit exceeded")
                return json.dumps(
                    {
                        "explicit_refs_llm": [
                            {
                                "source": "《說文》",
                                "ref_type": "明引书名",
                                "verbatim_span": "《說文》",
                            },
                            {
                                "source": "鄭玄",
                                "ref_type": "明引人名",
                                "verbatim_span": "鄭玄曰",
                            },
                        ],
                        "exegetical_types": ["词义疏通", "义理发挥"],
                        "exegetical_summary": "引《說文》与鄭玄之说疏通经义。",
                    },
                    ensure_ascii=False,
                )

            analyzer = CommentaryAnalyzer(
                model_name="gemini-helium",
                batch_size=10,
                max_retries=3,
                base_backoff_sec=1.0,
                state_dir=state_dir,
                sleep_fn=lambda sec: sleeps.append(sec),
                call_fn=rate_limited_call,
            )

            recs = [
                _make_sample_record(
                    "demo_0001",
                    "學而時習之。",
                    "注云：《說文》訓學為覺，鄭玄曰時習者學者以時誦習之。",
                    explicit_refs_regex=["注云", "《說文》"],
                )
            ]
            split_res = SplitResult(
                book_name="phase2_export_demo",
                records=recs,
                stats={
                    "total_records": 1,
                    "commentary_count": 1,
                    "variant_count": 0,
                    "front_matter_count": 0,
                    "back_matter_count": 0,
                    "front_back_count": 0,
                    "unaligned_review_count": 0,
                    "needs_review_count": 0,
                    "matched_a_chars": 5,
                    "total_a_chars": 5,
                    "a_coverage_pct": 100.0,
                    "bracket_warning_count": 0,
                    "used_lis": False,
                    "lis_anchor_count": 0,
                },
                bracket_warnings=[],
                used_lis=False,
                lis_anchor_count=0,
            )

            analyzer.analyze_result(split_res)
            self.assertEqual(attempts["n"], 2)
            self.assertEqual(sleeps, [1.0])

            book_dir = export_all(split_res, output_root=out_root)

            # 1. 校验 records.jsonl 回写
            jsonl_obj = json.loads((book_dir / "records.jsonl").read_text(encoding="utf-8").strip())
            self.assertEqual(tuple(jsonl_obj.keys()), RECORD_SCHEMA_KEYS)
            self.assertEqual(jsonl_obj["exegetical_types"], ["词义疏通", "义理发挥"])
            self.assertEqual(jsonl_obj["exegetical_summary"], "引《說文》与鄭玄之说疏通经义。")
            self.assertEqual(jsonl_obj["verified_sources"], [])
            self.assertEqual(jsonl_obj["verification_status"], "unverified_external")

            # 2. 校验 parallel_view.md 附带注解体例与思路摘要
            pv_text = (book_dir / "parallel_view.md").read_text(encoding="utf-8")
            self.assertIn("注解体例", pv_text)
            self.assertIn("词义疏通", pv_text)
            self.assertIn("引《說文》与鄭玄之说疏通经义。", pv_text)

            # 3. 校验 split_report.xlsx 三工作表
            wb = load_workbook(book_dir / "split_report.xlsx")
            self.assertEqual(wb.sheetnames, ["分离明细表", "明引书目频次表", "注解体例分布统计"])

            ws_refs = wb["明引书目频次表"]
            ref_rows = {
                ws_refs.cell(r, 2).value: ws_refs.cell(r, 3).value
                for r in range(2, ws_refs.max_row + 1)
            }
            self.assertEqual(ref_rows.get("《說文》"), "正则 / LLM")
            self.assertEqual(ref_rows.get("鄭玄"), "LLM")
            self.assertEqual(ref_rows.get("注云"), "正则")

            ws_style = wb["注解体例分布统计"]
            style_counts = {
                ws_style.cell(r, 2).value: ws_style.cell(r, 3).value
                for r in range(2, ws_style.max_row + 1)
            }
            self.assertEqual(style_counts.get("词义疏通"), 1)
            self.assertEqual(style_counts.get("义理发挥"), 1)
            self.assertEqual(style_counts.get("音训"), 0)

    def test_06_missing_or_placeholder_api_key_graceful_handling(self) -> None:
        """补充验证：未配置/占位符 .env 时，检测函数与 CLI --analyze 优雅退出不抛 traceback."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            missing_env = tmp_path / "missing.env"
            ok1, code1, _ = check_api_key_status(missing_env)
            self.assertFalse(ok1)
            self.assertEqual(code1, "missing_file")

            empty_env = tmp_path / "empty.env"
            empty_env.write_text("GEMINI_API_KEY=\n", encoding="utf-8")
            ok2, code2, _ = check_api_key_status(empty_env)
            self.assertFalse(ok2)
            self.assertEqual(code2, "empty")

            placeholder_env = tmp_path / "placeholder.env"
            placeholder_env.write_text(
                "GEMINI_API_KEY=your_gemini_api_key_here\n", encoding="utf-8"
            )
            ok3, code3, _ = check_api_key_status(placeholder_env)
            self.assertFalse(ok3)
            self.assertEqual(code3, "placeholder")

            # CLI --analyze 在未配置有效 Key 时优雅退出（返回码 2 且 stderr 给出中文提示）
            a_file = tmp_path / "a.txt"
            b_file = tmp_path / "b.txt"
            a_file.write_text("子曰：學而時習之，不亦說乎？", encoding="utf-8")
            b_file.write_text("子曰：學而時習之，（注：學效也。）不亦說乎？", encoding="utf-8")

            # 仅当项目根 .env 当前未填真实 key 时执行该 CLI 退出码断言（避免干扰已配 Key 的开发者）
            root_ok, _, _ = check_api_key_status(PROJECT_ROOT / ".env")
            if not root_ok:
                err_buf = io.StringIO()
                with redirect_stderr(err_buf):
                    rc = cli_main.main(
                        [
                            "--a",
                            str(a_file),
                            "--b",
                            str(b_file),
                            "--name",
                            "no_key_cli",
                            "--analyze",
                            "--output-dir",
                            str(tmp_path / "out"),
                        ]
                    )
                self.assertEqual(rc, 2)
                self.assertIn("GEMINI_API_KEY", err_buf.getvalue())

    def test_07_streamlit_app_smoke_without_api_key(self) -> None:
        """补充验证：app.py 在未填 API Key 时正常启动、离线分离可用且筛选/状态持久化不崩溃."""
        at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=15).run()
        self.assertFalse(at.exception, f"app.py 启动异常: {at.exception}")

        # 模拟上传 A / B 文本并点击「第一步：运行离线 A/B 分离」
        a_bytes = "子曰：學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？".encode("utf-8")
        b_bytes = (
            "子曰：學而時習之，（注云：《說文》云學覺悟也。）不亦說乎？"
            "有朋自遠方來，不亦樂乎？"
        ).encode("utf-8")
        at.sidebar.file_uploader[0].upload("a.txt", a_bytes)
        at.sidebar.file_uploader[1].upload("b.txt", b_bytes)
        at.sidebar.text_input(key="book_name_input").set_value("st_smoke_book").run()
        self.assertFalse(at.exception, f"上传文件后异常: {at.exception}")

        at.button(key="btn_run_split").click().run()
        self.assertFalse(at.exception, f"点击离线分离按钮异常: {at.exception}")
        self.assertIsNotNone(at.session_state["split_result"])
        self.assertEqual(len(at.session_state["export_bytes"]), 5)

        # 切换筛选条件后，session_state 中的分离结果与导出字节流应保持不丢失
        at.text_input(key="filter_keyword").set_value("說文").run()
        self.assertFalse(at.exception)
        self.assertIsNotNone(at.session_state["split_result"])
        self.assertEqual(len(at.session_state["export_bytes"]), 5)

        # 未配置真实 API Key 时，阶段二分析按钮应为禁用状态
        root_ok, _, _ = check_api_key_status(PROJECT_ROOT / ".env")
        if not root_ok:
            self.assertTrue(at.button(key="btn_run_analyze").disabled)

        # 清理测试在 output/ 下生成的临时目录
        smoke_out = PROJECT_ROOT / "output" / "st_smoke_book"
        if smoke_out.exists():
            import shutil

            shutil.rmtree(smoke_out, ignore_errors=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
