# guji-commentary-splitter（古籍 A/B 文本注疏分离与分析工作台）

面向古籍整理与训诂研究的本地工具，分为两个严格解耦的阶段：

- **第一阶段（Phase 1，默认模式）**：100% 纯离线、确定性的古籍白文（A 文本）与带注疏本（B 文本）对齐及注疏分离引擎。**无需 API Key、无需 `.env`、无需联网**。
- **第二阶段（Phase 2，可选模式）**：基于 `google-genai` SDK 的离线注解体例与显性明引字面分析 + 本地 Streamlit 交互工作台 + Windows 一键启动脚本。包含内容哈希防错位断点缓存、小批次容错降级与代码层防幻觉字面校验护栏。

---

## 一、核心特性

### 第一阶段（纯离线确定性引擎）
1. **双轨页码溯源注释继承（`core/provenance.py`）**
   - 兼容 `<!-- PDF_Page: 12 | Header: 卷五 | Orig_Page: 五下 -->` 与 `<!-- Page 12 -->` 两种页码注释格式。
   - 比对层自动剥离注释，按原始字符区间精确追踪跨页记录的 `pdf_page_start`、`pdf_page_end`、`header` 与 `orig_page`。
2. **无损归一化与平衡括号防吞书掩码（`core/normalizer.py`）**
   - 比对层支持 OpenCC 繁转简与可扩展异体字表（`variants_map.json`），跳过空白、标点、Markdown 标题符（`#`）与 HTML 注释。
   - 所有导出文本均通过 `orig_indices` 从原书切片还原，**绝不篡改原始繁体字、异体字与标点**。
   - 默认对闭合完整、无嵌套错乱且内部长度 `<= 1500` 字的夹注括号（`（）`、`〔〕`、`【】`）启用掩码；遇残缺未闭合或超长括号自动退化为普通文本并输出告警。
3. **两级长文本确定性对齐（`core/splitter.py`）**
   - **第一级（LIS 全局强锚点切块）**：A 归一化长度 `> 3000` 字时启用，提取 A 唯一 N-gram（10 字，稀疏回退 8 字），结合 B 侧 1–3 次命中、对角线最大精确匹配（MEM）归并与局部密度加权 LIS，杜绝 B 比 A 长 5–10 倍时的错位。
   - **第二级（局部精对齐 + 伪锚点清理）**：块内执行 `difflib.SequenceMatcher(autojunk=False)`，清理两侧均为非空差异段的 `< min_anchor_len`（默认 3 字）孤立短匹配，防止“之乎者也曰云”切碎注文。
4. **五类记录判定与离线明引预提取**
   - 自动区分 `front_matter`、`back_matter`、`commentary`、`variant`、`unaligned_review`，完整保护混合替换块与未对齐段落。
   - 离线正则预提取显性书名号 `《...》` 与常见注疏引导词（`按：`、`注云`、`疏云`、`正义曰`、`集解` 等）。

### 第二阶段（可选 Gemini 注解分析 + 本地交互界面）
1. **可选注解体例与显性明引分析（`core/analyzer.py`）**
   - 仅分析 `record_type == "commentary"` 的记录，仅发送 `anchor_sentence` 与 `commentary_text`。
   - **内容哈希断点缓存**：缓存存于 `state/<书名>_analysis_cache.json`，以 `sha256(anchor_sentence + "||" + commentary_text + "||" + model_name)` 为唯一键（绝不使用顺序编号 `anchor_id`），每完成一个小批次立即落盘。
   - **容错降级**：支持小批次请求（默认 10 条）、HTTP 429/超时指数退避重试，以及批次 JSON 异常时自动降级为逐条重试。
   - **代码层防幻觉护栏**：强制结构化 JSON 输出；后处理逐条校验 `verbatim_span` 去除空白与标点后必须为 `commentary_text` 的真实子串，越界编造项自动拦截并记录日志；强制锁定 `verified_sources = []` 与 `verification_status = "unverified_external"`。
2. **本地 Streamlit 交互界面（`app.py`）与 Windows 一键启动**
   - 通过 `st.session_state` 持久化分离结果、分析结果与五件套下载字节流。
   - 独立分离按钮与分析按钮；分析前直观展示「待分析注文总数 / 已命中缓存数 / 本次预计新增调用条数」，未配置 `.env` 时禁用分析按钮且不影响离线分离与导出下载。

---

## 二、目录结构

```text
guji-commentary-splitter/
├── core/
│   ├── __init__.py
│   ├── provenance.py       # HTML 页码溯源解析与起止页追踪
│   ├── normalizer.py       # 无损归一化、异体字映射、索引还原与平衡括号掩码
│   ├── splitter.py         # 两级确定性 B - A 对齐、伪锚点过滤与五类记录判定
│   ├── analyzer.py         # 阶段二可选 Gemini 注解体例与明引分析（内容哈希缓存 + 字面护栏）
│   └── exporter.py         # JSONL / Markdown / 3 工作表 Excel 标准化五件套导出
├── tests/
│   ├── test_splitter.py    # 阶段一 9 类古籍真实边界场景 + CLI 单元测试
│   └── test_analyzer.py    # 阶段二 Mock 单元测试（缓存/护栏/锁定/降级容错）
├── input_texts/            # 本地输入目录（启动自动创建，.gitignore 已屏蔽）
├── output/                 # 标准化输出目录（启动自动创建，.gitignore 已屏蔽）
├── state/                  # 断点缓存目录（启动自动创建，.gitignore 已屏蔽）
├── app.py                  # 本地 Streamlit 交互界面
├── 一键启动界面.bat          # Windows 一键启动脚本
├── config.json             # 分离阈值与 LLM 模型/批次配置
├── variants_map.json       # 可扩展古籍异体字归一化词表（仅用于比对层）
├── main.py                 # 命令行入口
├── requirements.txt        # 依赖清单
├── .env.example            # API Key 环境变量模板
├── .gitignore
└── README.md
```

---

## 三、安装与 `.env` 配置

需要 Python 3.10+。在项目根目录打开终端执行：

```powershell
# 1. 创建虚拟环境
python -m venv .venv

# 2. 安装全部依赖
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 配置第二阶段 `.env`（仅在需要启用 Gemini 分析时配置）

> 如仅使用第一阶段纯离线注疏分离与界面预览，**无需配置 `.env`**。

1. 将根目录的 `.env.example` 复制一份并命名为 `.env`（若项目目录中已存在占位文件 `.env`，直接打开编辑即可）。
2. 在 `.env` 中填入您的 Gemini API Key：
   ```env
   GEMINI_API_KEY=您的真实API_Key
   ```
3. **填完后请务必按 `Ctrl+S` 保存**（确认编辑器标签页上没有未保存白点）。
4. `.env` 已加入 `.gitignore`，不会被提交到仓库，程序也严禁将密钥写入任何日志或导出文件。
5. 默认模型在 `config.json` 的 `llm.model` 中配置（当前为 `gemini-helium`，如需切换其他可用 Gemini 模型，可直接修改 `config.json` 或在 CLI 使用 `--model <模型名>` 覆盖）。

---

## 四、使用方式

### 方式 A：Windows 双击启动本地图形界面（推荐）

直接双击项目根目录的 **`一键启动界面.bat`**，脚本会自动切换 UTF-8 编码、检查 `.venv` 环境并启动本地 Streamlit 界面：

1. 在左侧边栏选择「上传本地文件」或「从 `input_texts/` 选择」，指定 A/B 文本与书名。
2. 点击主界面的 **「运行离线 A/B 分离」**，立即查看统计卡片、多维筛选预览并下载五件套。
3. 如已配置 `.env`，在左侧设置试跑条数上限（默认 `10` 条，设为 `0` 表示全量），核对「待分析注文总数 / 已命中缓存数 / 本次预计新增调用条数」后，点击 **「运行可选 Gemini 注解分析」**，完成后所有导出文件将同步更新。

### 方式 B：命令行 CLI（`main.py`）

1. **纯离线第一阶段分离（默认关闭分析，零 API 依赖）**：

```powershell
.\.venv\Scripts\python.exe main.py `
  --a input_texts/lunyu_baiwen.txt `
  --b input_texts/lunyu_zhushu.txt `
  --name 论语注疏
```

2. **开启第二阶段 Gemini 注解分析（推荐先小样本试跑 `--max-items 10`）**：

```powershell
.\.venv\Scripts\python.exe main.py `
  --a input_texts/lunyu_baiwen.txt `
  --b input_texts/lunyu_zhushu.txt `
  --name 论语注疏 `
  --analyze `
  --max-items 10
```

### 命令行参数一览

| 参数 | 必填 | 说明 |
| --- | --- | --- |
| `--a <白文路径>` | 是 | A 文本路径（纯白文/原典底本，`.txt` 或 `.md`） |
| `--b <注本路径>` | 是 | B 文本路径（同一典籍带注疏本，`.txt` 或 `.md`） |
| `--name <书名>` | 是 | 典籍名称，用于生成 `output/<书名>/`、`anchor_id` 与断点缓存文件名 |
| `--no-t2s` | 否 | 关闭 OpenCC 繁简归一化（默认开启） |
| `--no-bracket-mask` | 否 | 关闭 B 文本平衡括号掩码（默认开启） |
| `--min-anchor-len <整数>` | 否 | 覆盖 `config.json` 中的伪锚点最小保留字数（默认 `3`） |
| `--variant-max-len <整数>` | 否 | 覆盖 `config.json` 中的异文最大字数阈值（默认 `6`） |
| `--analyze` | 否 | 显式开启阶段二 Gemini 注解体例与显性明引分析（默认关闭，需 `.env`） |
| `--max-items <整数>` | 否 | 限制本次最多新增分析的未缓存注文条数（`0` 为不限，配合 `--analyze` 使用） |
| `--model <模型名>` | 否 | 覆盖 `config.json` 中的 `llm.model` 模型名（配合 `--analyze` 使用） |

---

## 五、标准化输出说明（`output/<书名>/`）

1. **`records.jsonl`**：严格固定 15 字段结构化记录：
   - `anchor_id`、`provenance`、`record_type`、`anchor_sentence`、`matched_a_segment`、`commentary_text`、`a_variant_text`、`needs_review`、`review_reason`、`explicit_refs_regex`
   - 阶段二回写字段：`explicit_refs_llm`（含 `source`/`ref_type`/`verbatim_span`）、`exegetical_types`（限定 7 类枚举）、`exegetical_summary`（一句话客观概括）
   - 外部核校锁定字段：`verified_sources`（固定 `[]`）、`verification_status`（固定 `"unverified_external"`）
2. **`parallel_view.md`**：正文与注文逐条对照稿；运行阶段二后，自动在对应注文下方附带注解体例标签、一句话思路摘要与 LLM 显性明引。
3. **`commentary_only.md`**：仅含 `record_type == "commentary"` 的纯注文汇总。
4. **`review_queue.md`**：集中列出所有 `needs_review == true`、`variant`、`unaligned_review`、括号告警及序跋摘要。
5. **`split_report.xlsx`**：包含 **3 个工作表**：
   - **「分离明细表」**：全字段明细（含 LLM 明引、注解体例、思路摘要与核验状态）；
   - **「明引书目频次表」**：汇总显性引书/引述对象频次，标明提取来源（`正则` / `LLM` / `正则 / LLM`）；
   - **「注解体例分布统计」**：统计 7 类注解体例（`音训`、`词义疏通`、`史实考证`、`校勘异文`、`义理发挥`、`章句结构`、`其他`）的条数与占比；未运行阶段二时保留表头并提示「尚未运行注解分析」。

---

## 六、运行自检测试

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
