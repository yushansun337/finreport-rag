# A 股半导体 / AI 算力财报问答知识库（FinReport RAG）

基于 **12 家 A 股半导体与 AI 算力龙头公司 2025 年年度报告全文** 构建的全本地运行财报问答与溯源系统：从巨潮资讯自动下载 PDF，按行列还原财务表格并附带公司/章节/页码元数据切块，构建 **FAISS 稠密向量（`bge-m3`）+ Jieba BM25** 双路混合检索，接入本地 **Ollama（`qwen2.5:7b`）** 实现带可点击出处的 Web 问答，并完成 **10 题分层实测与一页结论复盘**。

---

## 页面实景截图

### 1. 单公司精确查表与出处高亮溯源（自动识别 `单位：千元`）
![单公司精确查表与高亮溯源](docs/screenshots/01_single_company_table_qa.png)

### 2. 跨公司多维对比问答与多公司证据栏
![跨公司多维对比问答](docs/screenshots/02_cross_company_comparison_qa.png)

---

## 已入库 12 家公司 2025 年报语料统计

数据来源：巨潮资讯网（`cninfo.com.cn`）官方披露 2025 年年度报告全文（共 **2,827 页**，生成 **7,500 个切块**，其中正文 **3,909 块**、按行列还原 Markdown 表格 **3,591 块**）。

| 代码 | 公司名称 | 细分赛道 | 交易所 | 页数 | 原始表格数 | 总切块（正文+表格） |
| --- | --- | --- | --- | ---: | ---: | ---: |
| 688981 | 中芯国际 | 晶圆代工 | 上交所科创板 | 232 | 274 | 616 (329+287) |
| 688256 | 寒武纪 | AI 算力芯片 | 上交所科创板 | 219 | 268 | 598 (318+280) |
| 688041 | 海光信息 | CPU 与 DCU 算力芯片 | 上交所科创板 | 231 | 267 | 625 (349+276) |
| 002371 | 北方华创 | 半导体设备 | 深交所主板 | 233 | 374 | 706 (325+381) |
| 688012 | 中微公司 | 刻蚀与薄膜设备 | 上交所科创板 | 259 | 286 | 601 (301+300) |
| 603501 | 韦尔股份 | CMOS 图像传感器 | 上交所主板 | 280 | 275 | 681 (380+301) |
| 603986 | 兆易创新 | 存储芯片与 MCU | 上交所主板 | 219 | 295 | 634 (327+307) |
| 688008 | 澜起科技 | 内存接口与 AI 互连芯片 | 上交所科创板 | 248 | 262 | 622 (344+278) |
| 600584 | 长电科技 | 先进封装测试 | 上交所主板 | 221 | 299 | 610 (290+320) |
| 688396 | 华润微 | 功率半导体 IDM | 上交所科创板 | 226 | 281 | 605 (315+290) |
| 002049 | 紫光国微 | 特种集成电路与安全芯片 | 深交所主板 | 181 | 221 | 512 (265+247) |
| 688072 | 拓荆科技 | 薄膜沉积设备 | 上交所科创板 | 278 | 313 | 690 (366+324) |

---

## 系统架构与核心实现

```text
cninfo.com.cn (12份2025年报PDF)
        │
        ▼  src/download_reports.py（自动匹配 orgId + 统一报告年度 + PDF 完整性校验）
data/raw_pdfs/*.pdf + manifest.json
        │
        ▼  src/parse_and_chunk.py（6进程并行：pdfplumber 行列还原 + PyMuPDF 正文提取）
           · 表前 65pt 自动提取表名与金额单位（如“单位：千元 / 元”）
           · 跨页续表自动衔接；超大表按行切块并每块重复表头
           · 兼容上交所双行章节标题与深交所单行章节标题，每块携带 公司/代码/章节/页码/类型
data/parsed/chunks.jsonl (7,500 chunks)
        │
        ▼  src/build_index.py（双路索引）
           ├── 稠密向量：FAISS IndexFlatIP + 本地 Ollama GPU bge-m3 (1024维, 8192上下文)
           └── 稀疏检索：Jieba (含金融专有词表) + BM25Okapi
data/index/{faiss.index, bm25.pkl, chunks_meta.json}
        │
        ▼  src/retriever.py + src/qa_engine.py + src/app.py
           · RRF 混合融合 + 公司路由 / 跨公司均衡召回开关
           · 本地 Ollama qwen2.5:7b 强制内联出处编号 [1][2]
           · FastAPI + 双栏 Web 页面（点击编号高亮对应还原表格与双路检索得分）
```

---

## 目录结构

```text
finreport-rag/
├── README.md                        # 项目说明与运行指南
├── requirements.txt                 # Python 依赖清单
├── src/
│   ├── config.py                    # 12 家公司列表、切块/索引/Ollama 配置与金融词表
│   ├── download_reports.py          # Step 1: 从巨潮资讯下载 12 份年报全文
│   ├── parse_and_chunk.py           # Step 2: PDF 正文提取、表格行列还原与元数据切块
│   ├── build_index.py               # Step 3a: 构建 FAISS (bge-m3) + Jieba BM25 双路索引
│   ├── retriever.py                 # Step 3b: Vector + BM25 RRF 混合检索与跨公司均衡路由
│   ├── qa_engine.py                 # Step 3c: 本地 Ollama 财报溯源问答引擎
│   └── app.py                       # Step 3d: FastAPI 后端与静态页面托管
├── web/
│   ├── index.html                   # 双栏财报问答前端
│   ├── style.css                    # 界面样式（支持表格滚动与证据高亮）
│   └── app.js                       # Markdown 表格渲染、可点击内联出处与得分面板
├── eval/
│   ├── questions.json               # 10 道分层评测题（含 3 道跨公司 / 2 道 12 家全景题）
│   ├── run_eval.py                  # 自动化评测脚本（含纯全局 Top-K 消融对照）
│   └── eval_results.json            # 10 题完整实测日志（召回块、得分、答案、耗时）
└── docs/
    ├── eval_records.md              # 10 题逐题人工核验记录（召回块/对错/错因）
    ├── conclusion.md                # 一页结论报告（哪类答得好、哪类翻车、为什么）
    └── screenshots/                 # 真实浏览器实测截图
```

---

## 快速复现与运行指南

### 1. 环境准备
```bash
conda create -y -n finreport-rag python=3.11
conda activate finreport-rag
pip install -r requirements.txt
```
确保本地已安装并运行 **Ollama**，并已拉取/注册 `bge-m3` 与 `qwen2.5:7b` 模型：
```bash
ollama pull bge-m3
ollama pull qwen2.5:7b
```

### 2. 一键流水线执行
```bash
# Step 1: 从巨潮资讯下载 12 家半导体公司最新完整年报 PDF
python -m src.download_reports

# Step 2: 6 进程并行解析 PDF、表格行列还原与带元数据切块（约 35 秒）
python -m src.parse_and_chunk

# Step 3: 构建 FAISS (bge-m3) + Jieba BM25 双路索引（RTX 3060 约 3 分钟）
python -m src.build_index

# Step 4: 运行 10 道评测题（生成 eval/eval_results.json）
python -m eval.run_eval

# Step 5: 启动交互式问答 Web 页面
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```
打开浏览器访问 `http://127.0.0.1:8000` 即可提问与点击溯源。

---

## 核心交付文档

- **逐题实测记录（召回块 + 消融对照 + 对错判定 + 错因定位）**：[docs/eval_records.md](docs/eval_records.md)
- **一页结论报告（哪类题答得好、哪类翻车、为什么、如何改进）**：[docs/conclusion.md](docs/conclusion.md)
- **原始机器评测数据**：[eval/eval_results.json](eval/eval_results.json)
