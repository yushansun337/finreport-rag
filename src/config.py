from pathlib import Path
from typing import Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_PDF_DIR = DATA_DIR / "raw_pdfs"
PARSED_DIR = DATA_DIR / "parsed"
INDEX_DIR = DATA_DIR / "index"
EVAL_DIR = BASE_DIR / "eval"
DOCS_DIR = BASE_DIR / "docs"
WEB_DIR = BASE_DIR / "web"

for d in [RAW_PDF_DIR, PARSED_DIR, INDEX_DIR, EVAL_DIR, DOCS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# 12 家 A 股半导体 / AI 算力核心公司（覆盖晶圆代工、AI 芯片、CPU/DCU、设备、设计、存储、封测、功率 IDM）
COMPANIES: List[Dict[str, str]] = [
    {"code": "688981", "name": "中芯国际", "aliases": ["中芯国际", "SMIC", "688981"], "exchange": "sse", "subsector": "晶圆代工"},
    {"code": "688256", "name": "寒武纪", "aliases": ["寒武纪", "寒武纪-U", "688256"], "exchange": "sse", "subsector": "AI算力芯片"},
    {"code": "688041", "name": "海光信息", "aliases": ["海光信息", "海光", "688041"], "exchange": "sse", "subsector": "CPU与DCU算力芯片"},
    {"code": "002371", "name": "北方华创", "aliases": ["北方华创", "002371"], "exchange": "szse", "subsector": "半导体设备"},
    {"code": "688012", "name": "中微公司", "aliases": ["中微公司", "中微半导体", "688012"], "exchange": "sse", "subsector": "刻蚀与薄膜设备"},
    {"code": "603501", "name": "韦尔股份", "aliases": ["韦尔股份", "豪威集团", "603501"], "exchange": "sse", "subsector": "CMOS图像传感器"},
    {"code": "603986", "name": "兆易创新", "aliases": ["兆易创新", "603986"], "exchange": "sse", "subsector": "存储芯片与MCU"},
    {"code": "688008", "name": "澜起科技", "aliases": ["澜起科技", "澜起", "688008"], "exchange": "sse", "subsector": "内存接口与AI互连芯片"},
    {"code": "600584", "name": "长电科技", "aliases": ["长电科技", "600584"], "exchange": "sse", "subsector": "先进封装测试"},
    {"code": "688396", "name": "华润微", "aliases": ["华润微", "华润微电子", "688396"], "exchange": "sse", "subsector": "功率半导体IDM"},
    {"code": "002049", "name": "紫光国微", "aliases": ["紫光国微", "002049"], "exchange": "szse", "subsector": "特种集成电路与安全芯片"},
    {"code": "688072", "name": "拓荆科技", "aliases": ["拓荆科技", "688072"], "exchange": "sse", "subsector": "薄膜沉积设备"},
]

# 切块参数
CHUNK_SIZE = 650
CHUNK_OVERLAP = 120
MAX_TABLE_CHUNK_SIZE = 1500

# 本地开源 Embedding 模型（通过本地 Ollama GPU /api/embed 运行，8192 上下文支持长表格无截断）
EMBEDDING_MODEL_NAME = "bge-m3"
BGE_QUERY_INSTRUCTION = ""

# 本地 Ollama 配置
OLLAMA_BASE_URL = "http://127.0.0.1:11434"
OLLAMA_MODEL = "qwen2.5:7b"

# 混合检索参数
DEFAULT_TOP_K = 8
RRF_K = 60
DEFAULT_VECTOR_WEIGHT = 0.55
DEFAULT_BM25_WEIGHT = 0.45

# 金融专有词表（用于 jieba 分词增强 BM25 精度）
FINANCIAL_TERMS = [
    "中芯国际", "寒武纪", "海光信息", "北方华创", "中微公司", "韦尔股份", "豪威集团",
    "兆易创新", "澜起科技", "长电科技", "华润微", "紫光国微", "拓荆科技",
    "营业收入", "营业成本", "归母净利润", "扣非净利润", "毛利率", "净利率",
    "研发投入", "研发费用", "研发人员", "研发投入占营业收入比例", "资本化",
    "经营活动产生的现金流量净额", "资产负债率", "存货账面价值", "存货跌价准备",
    "应收账款", "合同负债", "在建工程", "固定资产", "加权平均净资产收益率",
    "基本每股收益", "前五名客户", "前五名供应商", "先进制程", "成熟制程",
    "晶圆代工", "刻蚀设备", "薄膜沉积", "高端处理器", "协处理器", "内存接口芯片",
    "图像传感器", "先进封装", "特种集成电路", "功率半导体", "AI算力",
    "同比增减", "同比变动", "主要会计数据", "主要财务指标", "管理层讨论与分析",
]
