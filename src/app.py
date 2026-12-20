"""
Step 3d: FastAPI 问答服务后端，提供知识库统计、纯检索调试、带出处问答接口，并托管前端静态页面。
"""
import json
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from src.config import COMPANIES, DEFAULT_TOP_K, INDEX_DIR, PARSED_DIR, RAW_PDF_DIR, WEB_DIR
from src.qa_engine import FinancialQAEngine
from src.retriever import HybridRetriever

state: Dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    retriever = HybridRetriever()
    qa_engine = FinancialQAEngine(retriever=retriever)
    state["retriever"] = retriever
    state["qa_engine"] = qa_engine
    yield
    state.clear()


app = FastAPI(
    title="A 股半导体财报问答知识库 (FinReport RAG)",
    description="向量 (FAISS + BGE) + BM25 混合检索 + 本地 Ollama 财报问答与出处溯源系统",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, description="用户提问")
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=24)
    mode: str = Field("hybrid", pattern="^(hybrid|vector|bm25)$")
    company_filter: Optional[str] = Field(None, description="限定单一公司名称，为空表示自动识别/全部")
    panoramic_balance: bool = Field(True, description="多公司或全景题是否启用跨公司均衡召回")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(DEFAULT_TOP_K, ge=1, le=24)
    mode: str = Field("hybrid", pattern="^(hybrid|vector|bm25)$")
    company_filter: Optional[str] = None
    panoramic_balance: bool = True


@app.get("/api/stats")
def get_stats() -> Dict[str, Any]:
    """返回知识库统计信息、已入库公司清单、索引配置及 Ollama 运行状态。"""
    parse_stats: Dict[str, Any] = {}
    stats_file = PARSED_DIR / "parse_stats.json"
    if stats_file.exists():
        with open(stats_file, "r", encoding="utf-8") as f:
            parse_stats = json.load(f)

    manifest = []
    manifest_file = RAW_PDF_DIR / "manifest.json"
    if manifest_file.exists():
        with open(manifest_file, "r", encoding="utf-8") as f:
            manifest = json.load(f)

    index_info: Dict[str, Any] = {}
    idx_file = INDEX_DIR / "index_info.json"
    if idx_file.exists():
        with open(idx_file, "r", encoding="utf-8") as f:
            index_info = json.load(f)

    qa_engine: FinancialQAEngine = state["qa_engine"]
    ollama_status = qa_engine.check_ollama()

    return {
        "companies": manifest or COMPANIES,
        "parse_stats": parse_stats,
        "index_info": index_info,
        "ollama": ollama_status,
    }


@app.post("/api/search")
def search_only(req: SearchRequest) -> Dict[str, Any]:
    """仅执行检索并返回召回块及双路分数，便于调试。"""
    retriever: HybridRetriever = state["retriever"]
    return retriever.search(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        company_filter=req.company_filter or None,
        panoramic_balance=req.panoramic_balance,
    )


@app.post("/api/ask")
def ask_question(req: AskRequest) -> Dict[str, Any]:
    """执行混合检索并调用本地 Ollama 生成带出处编号的答案。"""
    qa_engine: FinancialQAEngine = state["qa_engine"]
    try:
        return qa_engine.answer(
            question=req.question.strip(),
            top_k=req.top_k,
            mode=req.mode,
            company_filter=req.company_filter or None,
            panoramic_balance=req.panoramic_balance,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"问答生成失败：{exc}") from exc


# 静态前端托管
if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def serve_index():
    return FileResponse(str(WEB_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("src.app:app", host="127.0.0.1", port=8000, reload=False)
