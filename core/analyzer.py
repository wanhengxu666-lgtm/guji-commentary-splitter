"""Phase 2 optional Gemini exegetical style & explicit reference analyzer with content-hash caching and literal guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional, Sequence

from dotenv import dotenv_values

from core.normalizer import is_skip_char
from core.splitter import SplitResult

logger = logging.getLogger(__name__)

DEFAULT_LLM_MODEL = "gemini-helium"
DEFAULT_BATCH_SIZE = 10
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_ITEMS = 0

EXEGETICAL_TYPE_ENUM: tuple[str, ...] = (
    "音训",
    "词义疏通",
    "史实考证",
    "校勘异文",
    "义理发挥",
    "章句结构",
    "其他",
)

REF_TYPE_ENUM: tuple[str, ...] = (
    "明引书名",
    "明引人名",
    "引经",
    "引史",
)

_PLACEHOLDER_PATTERNS = {
    "your_gemini_api_key_here",
    "your_api_key_here",
    "your-api-key-here",
    "replace_with_your_key",
    "changeme",
    "todo",
    "xxx",
    "placeholder",
}

SYSTEM_INSTRUCTION = """你是一位严谨的古籍文献学与训诂学助手，仅对输入的单条古籍注文文本进行字面结构化分析。

【硬性约束 — 必须严格遵守】
1. 只分析输入中明确给出的 anchor_sentence 与 commentary_text 字面内容。
2. 严禁猜测或推断任何“暗引出处”，严禁补全注文中未明确写出的书名、篇名或作者名。
3. 严禁声称你检索或核验过任何外部典籍原书。
4. explicit_refs_llm 仅提取注文原文中字面明确出现的引书、引经、引史或明引人名，且每条的 verbatim_span 必须是 commentary_text 中原封不动截取的真实子串。若注文无任何明引，返回空数组 []。
5. exegetical_types 为多选数组，必须严格限定在以下 7 个枚举值内：
   ["音训", "词义疏通", "史实考证", "校勘异文", "义理发挥", "章句结构", "其他"]。
6. exegetical_summary 必须用客观简洁的一句话概括该条注文的注解思路，不得杜撰原文未提及的信息。
7. 必须严格输出符合 JSON Schema 的合法 JSON，不要输出多余解释文本。"""

_SINGLE_ITEM_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "explicit_refs_llm": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "source": {"type": "string"},
                    "ref_type": {"type": "string", "enum": list(REF_TYPE_ENUM)},
                    "verbatim_span": {"type": "string"},
                },
                "required": ["source", "ref_type", "verbatim_span"],
            },
        },
        "exegetical_types": {
            "type": "array",
            "items": {"type": "string", "enum": list(EXEGETICAL_TYPE_ENUM)},
        },
        "exegetical_summary": {"type": "string"},
    },
    "required": ["explicit_refs_llm", "exegetical_types", "exegetical_summary"],
}

_BATCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "item_index": {"type": "integer"},
                    "explicit_refs_llm": _SINGLE_ITEM_SCHEMA["properties"]["explicit_refs_llm"],
                    "exegetical_types": _SINGLE_ITEM_SCHEMA["properties"]["exegetical_types"],
                    "exegetical_summary": {"type": "string"},
                },
                "required": [
                    "item_index",
                    "explicit_refs_llm",
                    "exegetical_types",
                    "exegetical_summary",
                ],
            },
        }
    },
    "required": ["items"],
}


class MissingApiKeyError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing, empty, or still a template placeholder in .env."""

    def __init__(self, message: str, status_code: str = "missing") -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass
class AnalysisPlan:
    """Pre-flight summary shown to users before calling Gemini API."""

    book_name: str
    model_name: str
    cache_path: Path
    total_commentary: int
    cached_count: int
    uncached_count: int
    planned_new_calls: int


@dataclass
class AnalysisSummary:
    """Execution metrics returned after Phase 2 commentary analysis."""

    model_name: str
    cache_path: Path
    total_commentary: int
    cache_hits: int
    newly_analyzed: int
    skipped_by_limit: int
    failed_items: int
    hallucination_filtered: int
    batch_fallbacks: int
    errors: list[str] = field(default_factory=list)


def _safe_cache_stem(book_name: str) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\s]+', "_", book_name.strip()).strip("_.")
    return cleaned or "book"


def get_cache_path(book_name: str, state_dir: str | Path = "state") -> Path:
    """Return `state/<书名>_analysis_cache.json` and ensure `state/` exists."""
    sdir = Path(state_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    return sdir / f"{_safe_cache_stem(book_name)}_analysis_cache.json"


def compute_analysis_cache_key(
    anchor_sentence: str,
    commentary_text: str,
    model_name: str,
) -> str:
    """Content-addressed cache key: sha256(anchor_sentence + '||' + commentary_text + '||' + model_name).

    Never uses sequential anchor_id so threshold tweaks never cause mismatched cache reuse.
    """
    payload = f"{anchor_sentence}||{commentary_text}||{model_name}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_analysis_cache(cache_path: Path) -> dict[str, dict[str, Any]]:
    """Load breakpoint cache JSON from disk if present."""
    if not cache_path.exists():
        return {}
    try:
        data = json.loads(cache_path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning("读取断点缓存失败，将按空缓存处理 (%s): %s", cache_path, exc)
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(v, dict)}


def save_analysis_cache(cache_path: Path, cache: dict[str, dict[str, Any]]) -> None:
    """Atomically persist breakpoint cache to disk after each mini-batch."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(cache, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp_path, cache_path)


def check_api_key_status(env_path: str | Path = ".env") -> tuple[bool, str, str]:
    """Safely check GEMINI_API_KEY configuration in root `.env` without ever returning or logging the key.

    Distinguishes between:
    - missing `.env` file
    - empty `GEMINI_API_KEY`
    - template placeholder `GEMINI_API_KEY` (possible unsaved edit)
    - configured key
    """
    path = Path(env_path)
    if not path.exists():
        return (
            False,
            "missing_file",
            "未检测到项目根目录的 .env 文件。请复制 .env.example 为 .env，填入 GEMINI_API_KEY 后按 Ctrl+S 保存。",
        )

    values = dotenv_values(path)
    raw_val = values.get("GEMINI_API_KEY")
    if raw_val is None or not str(raw_val).strip():
        return (
            False,
            "empty",
            "检测到 .env 文件，但 GEMINI_API_KEY 为空。请在 .env 中填入真实密钥，并按 Ctrl+S 保存（确认编辑器标签页无未保存白点）。",
        )

    cleaned = str(raw_val).strip().strip('"').strip("'")
    lowered = cleaned.lower()
    if lowered in _PLACEHOLDER_PATTERNS or "your_gemini_api_key" in lowered or "your_api_key" in lowered:
        return (
            False,
            "placeholder",
            "检测到 .env 中的 GEMINI_API_KEY 仍是模板占位符。请替换为真实密钥，并检查是否已在编辑器中按 Ctrl+S 保存。",
        )

    return True, "configured", "已检测到 .env 中的 GEMINI_API_KEY 配置。"


def load_gemini_api_key(env_path: str | Path = ".env") -> str:
    """Read GEMINI_API_KEY strictly from project root `.env` (never hard-coded or logged)."""
    ok, code, msg = check_api_key_status(env_path)
    if not ok:
        raise MissingApiKeyError(msg, status_code=code)
    values = dotenv_values(Path(env_path))
    return str(values["GEMINI_API_KEY"]).strip().strip('"').strip("'")


def _strip_ws_and_punct(text: str) -> str:
    """Strip all whitespace and punctuation for strict literal substring guardrail verification."""
    return "".join(ch for ch in text if not is_skip_char(ch))


def sanitize_and_verify_item(
    raw_item: Any,
    commentary_text: str,
) -> tuple[dict[str, Any], int]:
    """Validate structured model output and enforce code-level literal anti-hallucination guardrails.

    Returns (sanitized_payload, hallucination_filtered_count).
    """
    if not isinstance(raw_item, dict):
        raise ValueError("单条分析结果不是 JSON 对象")

    norm_commentary = _strip_ws_and_punct(commentary_text)
    raw_refs = raw_item.get("explicit_refs_llm", [])
    if not isinstance(raw_refs, list):
        raise ValueError("explicit_refs_llm 必须是数组")

    verified_refs: list[dict[str, str]] = []
    seen_refs: set[tuple[str, str, str]] = set()
    filtered_count = 0

    for ref in raw_refs:
        if not isinstance(ref, dict):
            filtered_count += 1
            continue
        source = str(ref.get("source", "")).strip()
        ref_type = str(ref.get("ref_type", "")).strip()
        verbatim_span = str(ref.get("verbatim_span", "")).strip()

        if not source or not verbatim_span:
            filtered_count += 1
            continue

        norm_span = _strip_ws_and_punct(verbatim_span)
        if not norm_span or norm_span not in norm_commentary:
            filtered_count += 1
            logger.warning(
                "字面校验护栏拦截疑似编造明引：source=%r, verbatim_span=%r",
                source,
                verbatim_span,
            )
            continue

        if ref_type not in REF_TYPE_ENUM:
            ref_type = "明引书名" if ("《" in verbatim_span and "》" in verbatim_span) else "明引人名"

        dedup_key = (source, ref_type, verbatim_span)
        if dedup_key not in seen_refs:
            seen_refs.add(dedup_key)
            verified_refs.append(
                {
                    "source": source,
                    "ref_type": ref_type,
                    "verbatim_span": verbatim_span,
                }
            )

    raw_types = raw_item.get("exegetical_types", [])
    if not isinstance(raw_types, list):
        raise ValueError("exegetical_types 必须是数组")

    valid_types: list[str] = []
    for t in raw_types:
        t_str = str(t).strip()
        if t_str in EXEGETICAL_TYPE_ENUM and t_str not in valid_types:
            valid_types.append(t_str)
    if not valid_types:
        valid_types = ["其他"]

    summary = str(raw_item.get("exegetical_summary", "")).strip()
    if not summary:
        summary = "（未生成注解思路摘要）"

    return (
        {
            "explicit_refs_llm": verified_refs,
            "exegetical_types": valid_types,
            "exegetical_summary": summary,
        },
        filtered_count,
    )


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _is_retryable_error(exc: Exception) -> bool:
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    if isinstance(status, int) and (status == 429 or 500 <= status < 600):
        return True
    msg = str(exc).lower()
    retry_keywords = (
        "429",
        "resource_exhausted",
        "rate limit",
        "quota",
        "timeout",
        "timed out",
        "temporarily unavailable",
        "service unavailable",
        "connection",
        "503",
        "502",
        "504",
        "500",
    )
    return any(k in msg for k in retry_keywords)


def inspect_analysis_plan(
    records: Sequence[dict[str, Any]],
    book_name: str,
    model_name: str = DEFAULT_LLM_MODEL,
    max_items: int = 0,
    state_dir: str | Path = "state",
) -> AnalysisPlan:
    """Compute pre-flight counts (total commentaries / cache hits / planned new API calls)."""
    cache_path = get_cache_path(book_name, state_dir=state_dir)
    cache = load_analysis_cache(cache_path)

    commentaries = [r for r in records if r.get("record_type") == "commentary"]
    cached_count = 0
    uncached_unique_keys: set[str] = set()
    uncached_records = 0

    for rec in commentaries:
        key = compute_analysis_cache_key(
            rec.get("anchor_sentence", ""),
            rec.get("commentary_text", ""),
            model_name,
        )
        if key in cache:
            cached_count += 1
        else:
            uncached_records += 1
            uncached_unique_keys.add(key)

    unique_uncached = len(uncached_unique_keys)
    if max_items > 0:
        planned = min(unique_uncached, max_items)
    else:
        planned = unique_uncached

    return AnalysisPlan(
        book_name=book_name,
        model_name=model_name,
        cache_path=cache_path,
        total_commentary=len(commentaries),
        cached_count=cached_count,
        uncached_count=uncached_records,
        planned_new_calls=planned,
    )


def _build_batch_prompt(batch_items: Sequence[tuple[int, str, str]]) -> str:
    payload = [
        {
            "item_index": idx,
            "anchor_sentence": anchor_sentence,
            "commentary_text": commentary_text,
        }
        for idx, anchor_sentence, commentary_text in batch_items
    ]
    return (
        "请严格按照系统指令分析以下每一条古籍注文，仅依据字面内容输出 JSON 对象 "
        '{"items": [...]}，保证 item_index 与输入一一对应且数量完全一致：\n\n'
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


def _build_single_prompt(anchor_sentence: str, commentary_text: str) -> str:
    payload = {
        "anchor_sentence": anchor_sentence,
        "commentary_text": commentary_text,
    }
    return (
        "请严格按照系统指令分析以下单条古籍注文，仅依据字面内容输出符合 Schema 的 JSON 对象：\n\n"
        + json.dumps(payload, ensure_ascii=False, indent=2)
    )


class CommentaryAnalyzer:
    """Optional Phase 2 Gemini exegetical style & explicit reference analyzer."""

    def __init__(
        self,
        model_name: str = DEFAULT_LLM_MODEL,
        batch_size: int = DEFAULT_BATCH_SIZE,
        max_retries: int = DEFAULT_MAX_RETRIES,
        env_path: str | Path = ".env",
        state_dir: str | Path = "state",
        base_backoff_sec: float = 1.5,
        sleep_fn: Callable[[float], None] = time.sleep,
        call_fn: Optional[Callable[[str, dict[str, Any]], str]] = None,
    ) -> None:
        self.model_name = model_name
        self.batch_size = max(1, int(batch_size))
        self.max_retries = max(1, int(max_retries))
        self.env_path = Path(env_path)
        self.state_dir = Path(state_dir)
        self.base_backoff_sec = base_backoff_sec
        self._sleep = sleep_fn
        self._call_fn = call_fn
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            api_key = load_gemini_api_key(self.env_path)
            from google import genai  # Lazy import keeps Phase 1 completely SDK-free

            self._client = genai.Client(api_key=api_key)
        return self._client

    def _invoke_model(self, prompt: str, schema: dict[str, Any]) -> str:
        """Invoke Gemini Interactions API (or injected mock call_fn) with exponential backoff retry."""
        last_exc: Optional[Exception] = None
        for attempt in range(self.max_retries):
            try:
                if self._call_fn is not None:
                    return self._call_fn(prompt, schema)

                client = self._get_client()
                interaction = client.interactions.create(
                    model=self.model_name,
                    system_instruction=SYSTEM_INSTRUCTION,
                    input=prompt,
                    store=False,
                    generation_config={"temperature": 0.0},
                    response_format={
                        "type": "text",
                        "mime_type": "application/json",
                        "schema": schema,
                    },
                )
                text = getattr(interaction, "output_text", None)
                if not text:
                    raise ValueError("模型返回空响应")
                return str(text)
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries and _is_retryable_error(exc):
                    delay = self.base_backoff_sec * (2**attempt)
                    logger.warning(
                        "模型调用触发限流或临时错误（第 %d/%d 次），%.1fs 后重试: %s",
                        attempt + 1,
                        self.max_retries,
                        delay,
                        type(exc).__name__,
                    )
                    self._sleep(delay)
                    continue
                raise

        assert last_exc is not None
        raise last_exc

    def _parse_batch_response(
        self,
        raw_text: str,
        batch_records: Sequence[tuple[str, dict[str, Any]]],
    ) -> tuple[dict[str, dict[str, Any]], int]:
        parsed = json.loads(_strip_code_fences(raw_text))
        if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
            raise ValueError("批次响应缺少 items 数组")

        items = parsed["items"]
        if len(items) != len(batch_records):
            raise ValueError(
                f"批次返回条数不匹配：期望 {len(batch_records)}，实际 {len(items)}"
            )

        by_idx: dict[int, Any] = {}
        for item in items:
            if not isinstance(item, dict) or "item_index" not in item:
                raise ValueError("批次响应项缺少 item_index")
            idx_val = int(item["item_index"])
            if idx_val < 0 or idx_val >= len(batch_records) or idx_val in by_idx:
                raise ValueError(f"批次响应 item_index 非法或重复: {idx_val}")
            by_idx[idx_val] = item

        results: dict[str, dict[str, Any]] = {}
        total_filtered = 0
        for idx, (cache_key, rec) in enumerate(batch_records):
            sanitized, filtered = sanitize_and_verify_item(
                by_idx[idx],
                rec.get("commentary_text", ""),
            )
            results[cache_key] = sanitized
            total_filtered += filtered

        return results, total_filtered

    def _analyze_single(
        self,
        anchor_sentence: str,
        commentary_text: str,
    ) -> tuple[dict[str, Any], int]:
        prompt = _build_single_prompt(anchor_sentence, commentary_text)
        raw_text = self._invoke_model(prompt, _SINGLE_ITEM_SCHEMA)
        parsed = json.loads(_strip_code_fences(raw_text))
        return sanitize_and_verify_item(parsed, commentary_text)

    def analyze_records(
        self,
        records: list[dict[str, Any]],
        book_name: str,
        max_items: int = DEFAULT_MAX_ITEMS,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> AnalysisSummary:
        """Analyze `record_type == 'commentary'` records in-place with content-hash caching."""
        cache_path = get_cache_path(book_name, state_dir=self.state_dir)
        cache = load_analysis_cache(cache_path)

        commentary_records = [r for r in records if r.get("record_type") == "commentary"]
        total_commentary = len(commentary_records)

        # Deduplicate uncached work items by content hash while preserving first-seen order.
        work_queue: list[tuple[str, dict[str, Any]]] = []
        queued_keys: set[str] = set()
        cache_hits = 0

        for rec in commentary_records:
            key = compute_analysis_cache_key(
                rec.get("anchor_sentence", ""),
                rec.get("commentary_text", ""),
                self.model_name,
            )
            if key in cache:
                cache_hits += 1
            elif key not in queued_keys:
                queued_keys.add(key)
                work_queue.append((key, rec))

        if max_items > 0 and len(work_queue) > max_items:
            skipped_by_limit = len(work_queue) - max_items
            work_queue = work_queue[:max_items]
        else:
            skipped_by_limit = 0

        newly_analyzed = 0
        failed_items = 0
        hallucination_filtered = 0
        batch_fallbacks = 0
        errors: list[str] = []

        total_to_process = len(work_queue)
        processed = 0

        # Ensure API key exists before calling real SDK if there is uncached work.
        if total_to_process > 0 and self._call_fn is None:
            load_gemini_api_key(self.env_path)

        for start in range(0, total_to_process, self.batch_size):
            batch = work_queue[start : start + self.batch_size]
            batch_prompt_items = [
                (
                    idx,
                    rec.get("anchor_sentence", ""),
                    rec.get("commentary_text", ""),
                )
                for idx, (_, rec) in enumerate(batch)
            ]

            batch_succeeded = False
            try:
                if len(batch) == 1:
                    key, rec = batch[0]
                    sanitized, filtered = self._analyze_single(
                        rec.get("anchor_sentence", ""),
                        rec.get("commentary_text", ""),
                    )
                    cache[key] = sanitized
                    newly_analyzed += 1
                    hallucination_filtered += filtered
                    batch_succeeded = True
                else:
                    prompt = _build_batch_prompt(batch_prompt_items)
                    raw_text = self._invoke_model(prompt, _BATCH_SCHEMA)
                    batch_results, filtered = self._parse_batch_response(raw_text, batch)
                    cache.update(batch_results)
                    newly_analyzed += len(batch_results)
                    hallucination_filtered += filtered
                    batch_succeeded = True
            except Exception as batch_exc:
                # Degrade gracefully to per-item retry when batch parsing/count/API fails.
                if len(batch) > 1:
                    batch_fallbacks += 1
                    logger.warning(
                        "批次（%d 条）解析或调用异常，自动降级为逐条重试: %s",
                        len(batch),
                        batch_exc,
                    )
                    for key, rec in batch:
                        try:
                            sanitized, filtered = self._analyze_single(
                                rec.get("anchor_sentence", ""),
                                rec.get("commentary_text", ""),
                            )
                            cache[key] = sanitized
                            newly_analyzed += 1
                            hallucination_filtered += filtered
                        except Exception as item_exc:
                            failed_items += 1
                            err_msg = f"[{rec.get('anchor_id', '')}] 单条分析失败已跳过: {item_exc}"
                            errors.append(err_msg)
                            logger.error(err_msg)
                    batch_succeeded = True
                else:
                    failed_items += 1
                    rec = batch[0][1]
                    err_msg = f"[{rec.get('anchor_id', '')}] 单条分析失败已跳过: {batch_exc}"
                    errors.append(err_msg)
                    logger.error(err_msg)

            # Immediately flush cache to disk after each mini-batch for resumability.
            if batch_succeeded and cache:
                save_analysis_cache(cache_path, cache)

            processed += len(batch)
            if progress_callback is not None:
                progress_callback(
                    processed,
                    total_to_process,
                    f"已完成 {processed}/{total_to_process} 条新增分析（缓存命中 {cache_hits} 条）",
                )

        # Write back verified cached results to all matching commentary records and hard-lock verification fields.
        for rec in commentary_records:
            key = compute_analysis_cache_key(
                rec.get("anchor_sentence", ""),
                rec.get("commentary_text", ""),
                self.model_name,
            )
            cached_val = cache.get(key)
            if cached_val is not None:
                # Re-verify cached payload through literal guardrail so even legacy/edited caches are safe.
                try:
                    sanitized, filtered = sanitize_and_verify_item(
                        cached_val,
                        rec.get("commentary_text", ""),
                    )
                    rec["explicit_refs_llm"] = sanitized["explicit_refs_llm"]
                    rec["exegetical_types"] = sanitized["exegetical_types"]
                    rec["exegetical_summary"] = sanitized["exegetical_summary"]
                    hallucination_filtered += filtered
                except Exception as exc:
                    logger.warning("缓存条目校验失败，已跳过回写 (%s): %s", rec.get("anchor_id"), exc)

            # Hard lock external verification fields on every record.
            rec["verified_sources"] = []
            rec["verification_status"] = "unverified_external"

        if hallucination_filtered > 0:
            logger.info("字面校验护栏共拦截疑似越界/编造明引 %d 项。", hallucination_filtered)

        return AnalysisSummary(
            model_name=self.model_name,
            cache_path=cache_path,
            total_commentary=total_commentary,
            cache_hits=cache_hits,
            newly_analyzed=newly_analyzed,
            skipped_by_limit=skipped_by_limit,
            failed_items=failed_items,
            hallucination_filtered=hallucination_filtered,
            batch_fallbacks=batch_fallbacks,
            errors=errors,
        )

    def analyze_result(
        self,
        result: SplitResult,
        max_items: int = DEFAULT_MAX_ITEMS,
        progress_callback: Optional[Callable[[int, int, str], None]] = None,
    ) -> AnalysisSummary:
        """Convenience wrapper accepting a SplitResult."""
        return self.analyze_records(
            records=result.records,
            book_name=result.book_name,
            max_items=max_items,
            progress_callback=progress_callback,
        )
