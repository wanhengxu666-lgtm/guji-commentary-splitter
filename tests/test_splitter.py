"""Comprehensive unit tests covering all 9 classical Chinese edge-case scenarios and CLI/export contracts."""

from __future__ import annotations

import io
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import redirect_stdout

from openpyxl import load_workbook

from core.exporter import RECORD_SCHEMA_KEYS, export_all
from core.normalizer import load_variants_map
from core.splitter import GujiCommentarySplitter
import main as cli_main

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.json"
DEFAULT_VARIANTS_PATH = PROJECT_ROOT / "variants_map.json"


def _make_splitter(**overrides: object) -> GujiCommentarySplitter:
    with DEFAULT_CONFIG_PATH.open("r", encoding="utf-8") as f:
        cfg = json.load(f)
    cfg.update(overrides)
    variants = load_variants_map(DEFAULT_VARIANTS_PATH)
    return GujiCommentarySplitter(config=cfg, variants_map=variants)


class TestGujiCommentarySplitter(unittest.TestCase):
    """Test suite for Phase 1 deterministic offline commentary splitter."""

    def test_01_pure_inline_commentary_high_freq_chars_no_fragmentation(self) -> None:
        """场景 1：纯夹注插入（注文内故意包含“之、曰、学”等高频字，验证不被伪锚点切碎）."""
        splitter = _make_splitter()

        # 1a. 纯无括号插入注文，内含大量高频虚词及正文用字“之、曰、學、乎、者、也”
        raw_a = "子曰：學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？"
        raw_b = (
            "子曰：學而時習之，注曰：學之為言效也，學者必時時習之，又曰之乎者也，學而習之乃君子之務也。"
            "不亦說乎？有朋自遠方來，不亦樂乎？"
        )
        res = splitter.split(raw_a, raw_b, book_name="lunyu_case1")
        commentaries = [r for r in res.records if r["record_type"] == "commentary"]
        self.assertEqual(len(commentaries), 1, f"注文被意外切碎: {res.records}")
        self.assertIn("注曰：學之為言效也", commentaries[0]["commentary_text"])
        self.assertIn("學而習之乃君子之務也。", commentaries[0]["commentary_text"])
        self.assertFalse(commentaries[0]["needs_review"])
        self.assertAlmostEqual(res.stats["a_coverage_pct"], 100.0)

        # 1b. 伪锚点专项验证：即便注文前有 1 字缺失导致 SequenceMatcher 企图锚定注文内的“之”，
        # 伪锚点过滤器也应取消该 1 字孤立锚点，保持注文完整为 1 条。
        raw_a2 = "子曰：學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？"
        raw_b2 = (
            "子曰：學而時習，注曰：此章言學之為要，凡學必有之乎者也之義，不可廢也。"
            "不亦說乎？有朋自遠方來，不亦樂乎？"
        )
        res2 = splitter.split(raw_a2, raw_b2, book_name="lunyu_case1b")
        commentaries2 = [r for r in res2.records if r["record_type"] == "commentary"]
        self.assertEqual(len(commentaries2), 1, f"伪锚点过滤失效，注文被切碎: {res2.records}")
        self.assertEqual(commentaries2[0]["a_variant_text"], "之")
        self.assertIn("凡學必有之乎者也之義", commentaries2[0]["commentary_text"])
        self.assertTrue(commentaries2[0]["needs_review"])

    def test_02_bracket_mask_prevents_misalignment_on_quoted_original_sentence(self) -> None:
        """场景 2：括号夹注内完整复述原文句（验证平衡括号掩码能防止误锚定进括号内部）."""
        splitter = _make_splitter()
        raw_a = (
            "子曰：學而時習之，不亦說乎？"
            "有朋自遠方來，不亦樂乎？"
            "人不知而不慍，不亦君子乎？"
        )
        raw_b = (
            "子曰：學而時習之，"
            "（注云：此與下文「有朋自遠方來，不亦樂乎？人不知而不慍，不亦君子乎？」相呼應，詳見《論語正義》正义曰云云。）"
            "不亦說乎？"
            "有朋自遠方來，不亦樂乎？"
            "人不知而不慍，不亦君子乎？"
        )
        res = splitter.split(raw_a, raw_b, book_name="lunyu_case2")
        self.assertEqual(res.stats["a_coverage_pct"], 100.0)
        self.assertEqual(len(res.records), 1)
        rec = res.records[0]
        self.assertEqual(rec["record_type"], "commentary")
        self.assertFalse(rec["needs_review"])
        self.assertTrue(rec["commentary_text"].startswith("（注云："))
        self.assertTrue(rec["commentary_text"].endswith("云云。）"))
        self.assertIn("有朋自遠方來，不亦樂乎？", rec["commentary_text"])
        self.assertIn("《論語正義》", rec["explicit_refs_regex"])
        self.assertIn("注云", rec["explicit_refs_regex"])
        self.assertIn("正义曰", rec["explicit_refs_regex"])

    def test_03_unclosed_bracket_anti_book_swallowing(self) -> None:
        """场景 3：残缺未闭合括号（验证触发防吞书保护，不会把后文全部吞成注文）."""
        splitter = _make_splitter()
        raw_a = (
            "子曰：學而時習之，不亦說乎？"
            "有朋自遠方來，不亦樂乎？"
            "人不知而不慍，不亦君子乎？"
        )
        raw_b = (
            "子曰：學而時習之，"
            "（此處OCR遺漏右括號，僅為殘缺夾注。"
            "不亦說乎？"
            "有朋自遠方來，不亦樂乎？"
            "人不知而不慍，不亦君子乎？"
        )
        with self.assertLogs("core.normalizer", level="WARNING") as log_ctx:
            res = splitter.split(raw_a, raw_b, book_name="lunyu_case3")

        self.assertTrue(res.bracket_warnings, "未记录残缺括号防吞书告警")
        self.assertTrue(
            any("未闭合" in msg for msg in log_ctx.output),
            f"日志中未见未闭合警告: {log_ctx.output}",
        )
        # 后文正文必须完整对齐，不得被吞成注文
        self.assertEqual(res.stats["a_coverage_pct"], 100.0)
        commentaries = [r for r in res.records if r["record_type"] == "commentary"]
        self.assertEqual(len(commentaries), 1)
        self.assertIn("此處OCR遺漏右括號", commentaries[0]["commentary_text"])
        self.assertNotIn("有朋自遠方來", commentaries[0]["commentary_text"])
        self.assertNotIn("不亦君子乎", commentaries[0]["commentary_text"])

    def test_04_short_variant_classified_as_variant_with_review(self) -> None:
        """场景 4：1–2 字底本异文（验证归为 variant 且 needs_review=True）."""
        splitter = _make_splitter()
        raw_a = "子曰：學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？"
        raw_b = "子曰：學而時習之，不亦悅乎？有朋自異域來，不亦樂乎？"

        res = splitter.split(raw_a, raw_b, book_name="lunyu_case4")
        variants = [r for r in res.records if r["record_type"] == "variant"]
        self.assertEqual(len(variants), 2, f"期望 2 条异文记录，实际: {res.records}")

        self.assertEqual(variants[0]["a_variant_text"], "說")
        self.assertEqual(variants[0]["commentary_text"], "悅")
        self.assertTrue(variants[0]["needs_review"])
        self.assertEqual(variants[0]["review_reason"], "疑似正文异文或OCR差异")

        self.assertEqual(variants[1]["a_variant_text"], "遠方")
        self.assertEqual(variants[1]["commentary_text"], "異域")
        self.assertTrue(variants[1]["needs_review"])
        self.assertEqual(variants[1]["review_reason"], "疑似正文异文或OCR差异")

    def test_05_mixed_replace_block_preserves_a_variant_text(self) -> None:
        """场景 5：混合替换块（2 字异文紧跟长注文，验证归为 commentary 且完整保留 a_variant_text 并标 needs_review=True）."""
        splitter = _make_splitter()
        raw_a = "子曰：學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？"
        raw_b = (
            "子曰：學而時習之，不亦說乎？"
            "有朋自異域"
            "（集解：包曰：同門曰朋，古本作遠方，此據舊抄作異域。按：《說文》云域邦也。）"
            "來，不亦樂乎？"
        )
        res = splitter.split(raw_a, raw_b, book_name="lunyu_case5")
        self.assertEqual(len(res.records), 1)
        rec = res.records[0]
        self.assertEqual(rec["record_type"], "commentary")
        self.assertEqual(rec["a_variant_text"], "遠方")
        self.assertTrue(rec["needs_review"])
        self.assertEqual(rec["review_reason"], "注文前疑似夹杂正文异文")
        self.assertIn("異域", rec["commentary_text"])
        self.assertIn("同門曰朋", rec["commentary_text"])
        self.assertIn("《說文》", rec["explicit_refs_regex"])
        self.assertIn("集解", rec["explicit_refs_regex"])
        self.assertIn("按：", rec["explicit_refs_regex"])

    def test_06_front_matter_and_back_matter_separated(self) -> None:
        """场景 6：B 文本首尾多出序言与跋文（验证归为 front_matter 与 back_matter）."""
        splitter = _make_splitter()
        raw_a = "子曰：學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？"
        raw_b = (
            "重刻論語注疏序：余嘗校勘經籍，凡例悉依宋槧本。\n\n"
            "子曰：學而時習之，〔疏云：學謂誦習先王之道。〕不亦說乎？"
            "有朋自遠方來，不亦樂乎？\n\n"
            "跋：嘉慶十年歲次乙丑仲冬，校刊於金陵書局。"
        )
        res = splitter.split(raw_a, raw_b, book_name="lunyu_case6")
        types = [r["record_type"] for r in res.records]
        self.assertEqual(types, ["front_matter", "commentary", "back_matter"])
        self.assertIn("重刻論語注疏序", res.records[0]["commentary_text"])
        self.assertIn("疏云：學謂誦習先王之道", res.records[1]["commentary_text"])
        self.assertIn("嘉慶十年", res.records[2]["commentary_text"])
        self.assertEqual(res.stats["front_matter_count"], 1)
        self.assertEqual(res.stats["back_matter_count"], 1)

    def test_07_cross_page_dual_track_provenance_comments(self) -> None:
        """场景 7：跨页双轨页码注释（PDF_Page 12 跨到第 13 页，验证 pdf_page_start=12、pdf_page_end=13）."""
        splitter = _make_splitter()
        raw_a = (
            "子曰：學而時習之，不亦說乎？"
            "有朋自遠方來，不亦樂乎？"
            "人不知而不慍，不亦君子乎？"
        )
        raw_b = (
            "<!-- PDF_Page: 12 | Header: 卷五 | Orig_Page: 五下 -->"
            "子曰：學而時習之，"
            "（注：前半段在十二頁五下，詳釋學而時習之義。"
            "<!-- PDF_Page: 13 | Header: 卷五 | Orig_Page: 六上 -->"
            "後半段跨至十三頁六上，引《禮記》以證之。）"
            "不亦說乎？有朋自遠方來，不亦樂乎？"
            "<!-- Page 14 -->"
            "（注：此條位於第十四頁。）"
            "人不知而不慍，不亦君子乎？"
        )
        res = splitter.split(raw_a, raw_b, book_name="lunyu_case7")
        commentaries = [r for r in res.records if r["record_type"] == "commentary"]
        self.assertEqual(len(commentaries), 2)

        first = commentaries[0]
        self.assertEqual(first["provenance"]["pdf_page_start"], 12)
        self.assertEqual(first["provenance"]["pdf_page_end"], 13)
        self.assertEqual(first["provenance"]["header"], "卷五")
        self.assertEqual(first["provenance"]["orig_page"], "五下-六上")
        self.assertNotIn("<!--", first["commentary_text"])
        self.assertIn("前半段在十二頁五下", first["commentary_text"])
        self.assertIn("後半段跨至十三頁六上", first["commentary_text"])

        second = commentaries[1]
        self.assertEqual(second["provenance"]["pdf_page_start"], 14)
        self.assertEqual(second["provenance"]["pdf_page_end"], 14)
        self.assertIsNone(second["provenance"]["header"])
        self.assertIsNone(second["provenance"]["orig_page"])

    def test_08_traditional_simplified_variants_and_punctuation_lossless(self) -> None:
        """场景 8：繁简与异体字混用 + 标点差异（验证比对成功且导出原文保持原始繁体/异体字无损）."""
        splitter = _make_splitter()
        raw_a = "# 卷一\n子曰：为政以德，譬如北辰，居其所而众星共之。于群峰里说古道！"
        raw_b = (
            "子曰、爲政以德；譬如北辰，居其所而衆星共之。"
            "（注云：爲説於羣峯裏，皆保留原始繁體與異體字，不作改寫。）"
            "於羣峯裏説古道？"
        )
        res = splitter.split(raw_a, raw_b, book_name="lunyu_case8")
        # 跳过“卷一”以外的正文全部匹配（卷一在 A 开头作为标题无对应或同体）
        # 为了验证纯繁简+异体+标点差异下 100% 匹配，再测无多余标题文本
        raw_a_clean = "# 子曰：为政以德，譬如北辰，居其所而众星共之。于群峰里说古道！"
        res_clean = splitter.split(raw_a_clean, raw_b, book_name="lunyu_case8_clean")
        self.assertEqual(res_clean.stats["a_coverage_pct"], 100.0)
        self.assertEqual(res_clean.stats["variant_count"], 0)
        self.assertEqual(len(res_clean.records), 1)

        rec = res_clean.records[0]
        self.assertEqual(rec["record_type"], "commentary")
        # 导出注文必须原封不动保留繁体字、异体字与标点
        for glyph in ("爲", "説", "於", "羣", "峯", "裏", "繁體", "異體字"):
            self.assertIn(glyph, rec["commentary_text"])
        # 导出 A 侧锚点必须保留原始 A 文本（简体与原标点）
        self.assertIn("为政以德", rec["matched_a_segment"])
        self.assertIn("众星共之。", rec["matched_a_segment"])
        self.assertTrue(len(res.records) >= 1)

    def test_09_long_text_lis_chunking_and_standardized_exports(self) -> None:
        """场景 9：长文本模拟（A 超 3,500 字，B 超 A 的 5 倍且注文重复原文片段，验证 LIS 切块不错位且导出齐全）."""
        splitter = _make_splitter()

        # 构造 > 3,600 字的唯一古籍风格白文 A（240 句，每句 16 汉字，内容彼此唯一）
        # 使用汉字数字 + 干支 + 方位/典制词汇组合，确保每句 N-gram 在 A 中唯一
        stems = "甲乙丙丁戊己庚辛壬癸"
        branches = "子丑寅卯辰巳午未申酉戌亥"
        virtues = ["仁義", "禮智", "忠信", "孝悌", "廉恥", "恭敬", "寬柔", "剛毅", "明哲", "敦厚"]
        places = ["魯國", "齊邦", "晉境", "秦川", "楚澤", "宋郊", "衛邑", "鄭圃", "吳門", "越溪", "燕北", "趙南"]
        actions = ["修身齊家", "治國平天下", "格物致知", "誠意正心", "博學審問", "慎思明辨", "篤行不倦", "溫故知新"]
        digits_cn = "零一二三四五六七八九"

        def cn_num(k: int) -> str:
            h, rem = divmod(k, 100)
            t, u = divmod(rem, 10)
            return f"{digits_cn[h]}百{digits_cn[t]}十{digits_cn[u]}"

        sentences_a: list[str] = []
        for idx in range(1, 241):
            s = stems[(idx - 1) % len(stems)]
            b = branches[(idx - 1) % len(branches)]
            v = virtues[(idx - 1) % len(virtues)]
            p = places[(idx - 1) % len(places)]
            act = actions[(idx - 1) % len(actions)]
            sent = f"第{cn_num(idx)}章{s}{b}歲君子居{p}守{v}以{act}也。"
            sentences_a.append(sent)

        raw_a = "\n".join(sentences_a)
        self.assertGreater(len(raw_a), 3500)

        # 构造 B 文本：长度 > A 的 5 倍，且在注文中故意重复远处与近处原文片段（含括号与非括号两种形式）
        b_parts: list[str] = []
        for idx, sent in enumerate(sentences_a, start=1):
            page_no = (idx - 1) // 20 + 1
            if (idx - 1) % 20 == 0:
                b_parts.append(f"<!-- PDF_Page: {page_no} | Header: 卷一 | Orig_Page: {page_no}上 -->")
            b_parts.append(sent)
            # 故意在注文内复述本句及远处第 (idx+30) 句原文，测试括号掩码与 LIS 抗干扰能力
            distant_sent = sentences_a[(idx + 29) % len(sentences_a)]
            if idx % 2 == 1:
                note = (
                    f"（注云：此釋「{sent}」之義，與他章「{distant_sent}」相發明。"
                    f"按：《說文》訓解詳備，正義曰先儒皆以修德立言為本，集解亦引舊說闡發微旨，"
                    f"學者當反復涵泳以通全書大義，不可僅拘泥於章句訓詁之間也。）"
                )
            else:
                note = (
                    f"疏云：前文所言「{sent}」者，蓋承上啟下之語也。"
                    f"又《禮記》亦載其事，正義曰凡經傳言君子立身行道者，必以仁義禮智為先務，"
                    f"故後世諸儒詳加箋釋，反覆推明其理，使讀者知所依歸而不惑於歧途也。"
                )
            b_parts.append(note)

        raw_b = "\n".join(b_parts)
        self.assertGreater(len(raw_b), len(raw_a) * 5)

        res = splitter.split(raw_a, raw_b, book_name="long_guji_sim")
        self.assertTrue(res.used_lis, "A 超 3000 字时必须启用第一级 LIS 全局强锚点切块")
        self.assertGreater(res.lis_anchor_count, 20)
        self.assertGreaterEqual(
            res.stats["a_coverage_pct"],
            99.0,
            f"长文本对齐出现错位，覆盖率过低: {res.stats}",
        )
        self.assertEqual(res.stats["commentary_count"], len(sentences_a))

        # 验证标准化 5 份文件导出及 records.jsonl 预留字段齐全
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = export_all(res, output_root=tmp_dir)
            expected_files = [
                "records.jsonl",
                "parallel_view.md",
                "commentary_only.md",
                "review_queue.md",
                "split_report.xlsx",
            ]
            for fname in expected_files:
                fpath = out_dir / fname
                self.assertTrue(fpath.exists(), f"缺少输出文件: {fname}")
                self.assertGreater(fpath.stat().st_size, 0, f"输出文件为空: {fname}")

            # 校验 records.jsonl 严格 15 字段与未来阶段预留字段
            jsonl_lines = (out_dir / "records.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(jsonl_lines), len(res.records))
            for line in jsonl_lines:
                obj = json.loads(line)
                self.assertEqual(tuple(obj.keys()), RECORD_SCHEMA_KEYS)
                self.assertEqual(
                    set(obj["provenance"].keys()),
                    {"pdf_page_start", "pdf_page_end", "header", "orig_page"},
                )
                self.assertEqual(obj["explicit_refs_llm"], [])
                self.assertEqual(obj["exegetical_types"], [])
                self.assertEqual(obj["exegetical_summary"], "")
                self.assertEqual(obj["verified_sources"], [])
                self.assertEqual(obj["verification_status"], "unverified_external")

            # 校验 split_report.xlsx 三个工作表名称及内容（阶段二升级为 3 表）
            wb = load_workbook(out_dir / "split_report.xlsx")
            self.assertEqual(wb.sheetnames, ["分离明细表", "明引书目频次表", "注解体例分布统计"])
            ws_detail = wb["分离明细表"]
            ws_refs = wb["明引书目频次表"]
            ws_style = wb["注解体例分布统计"]
            self.assertEqual(ws_detail.max_row, len(res.records) + 1)
            self.assertGreater(ws_refs.max_row, 1)
            ref_items = [ws_refs.cell(r, 2).value for r in range(2, ws_refs.max_row + 1)]
            self.assertIn("《說文》", ref_items)
            self.assertIn("《禮記》", ref_items)
            self.assertEqual(ws_style.cell(2, 2).value, "尚未运行注解分析")

    def test_10_cli_end_to_end(self) -> None:
        """补充验证：main.py CLI 参数解析、统计摘要输出与端到端导出."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            a_file = tmp_path / "a.txt"
            b_file = tmp_path / "b.md"
            out_root = tmp_path / "out"

            a_file.write_text(
                "子曰：學而時習之，不亦說乎？有朋自遠方來，不亦樂乎？",
                encoding="utf-8-sig",
            )
            b_file.write_text(
                "<!-- PDF_Page: 1 | Header: 學而第一 | Orig_Page: 一上 -->"
                "序言：測試本序。\n"
                "子曰：學而時習之，（注云：見《說文》。）不亦說乎？"
                "有朋自遠方來，不亦樂乎？\n"
                "跋：測試本跋。",
                encoding="utf-8",
            )

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main.main(
                    [
                        "--a",
                        str(a_file),
                        "--b",
                        str(b_file),
                        "--name",
                        "cli_smoke",
                        "--min-anchor-len",
                        "3",
                        "--variant-max-len",
                        "6",
                        "--output-dir",
                        str(out_root),
                    ]
                )

            stdout_text = buf.getvalue()
            self.assertEqual(rc, 0)
            self.assertIn("总记录数", stdout_text)
            self.assertIn("注文数", stdout_text)
            self.assertIn("异文数", stdout_text)
            self.assertIn("序跋数", stdout_text)
            self.assertIn("待复核数", stdout_text)
            self.assertIn("A 正文覆盖率", stdout_text)
            self.assertTrue((out_root / "cli_smoke" / "records.jsonl").exists())
            self.assertTrue((out_root / "cli_smoke" / "split_report.xlsx").exists())
            self.assertTrue((PROJECT_ROOT / "input_texts").is_dir())
            self.assertTrue((PROJECT_ROOT / "output").is_dir())


if __name__ == "__main__":
    unittest.main(verbosity=2)
