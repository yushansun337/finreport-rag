"""
Step 3c: 基于本地 Ollama LLM 的财报问答引擎。
强制要求答案中的每个关键数字与事实都带有内联出处编号 [1][2]，
并在输出中附带结构化出处清单（公司、章节、页码、类型、检索分数）。
"""
import time
from typing import Any, Dict, List, Optional

import requests

from src.config import DEFAULT_TOP_K, OLLAMA_BASE_URL, OLLAMA_MODEL
from src.retriever import HybridRetriever

SYSTEM_PROMPT = """你是一名严谨的 A 股半导体行业财报研究分析师。请严格依据下面提供的【检索到的财报原文与还原表格片段】回答用户问题。

必须遵守以下规则：
1. **绝对忠实于原文**：所有金额、百分比、人数、同比变动、风险点均必须直接来自提供的证据片段，严禁编造、估算或臆测未在证据中出现的数字。
2. **核对金额单位**：读取表格时务必注意表头或表前的单位（如“元”、“千元”、“万元”、“亿元”、“%”），如需换算请同时保留原值或明确标明单位。
3. **强制标注出处**：在每个关键数据或结论后，用方括号标注对应证据编号，例如 `[1]` 或 `[2][5]`，不要虚构不存在的编号。
4. **明确说明缺失信息**：若某些公司或指标在检索到的片段中缺失、表格被截断或口径不一致，请如实指出“根据当前召回片段，XX 公司未包含该项数据”，切勿硬猜。
5. **结构清晰**：单公司事实题先给出核心结论再列要点；多公司对比或跨公司全景题请尽量使用 Markdown 表格汇总对比，再做简要总结。
"""


def build_context_block(hits: List[Dict[str, Any]]) -> str:
    """将检索命中的证据块格式化为带编号与完整元数据的 Prompt 上下文。"""
    parts: List[str] = []
    for idx, h in enumerate(hits, start=1):
        ctype = "表格" if h["chunk_type"] == "table" else "正文"
        header = (
            f"### 证据 [{idx}] | 公司：{h['company']}({h['stock_code']}) | "
            f"{h['year']}年年报 | 章节：{h['chapter']} | 第 {h['page']} 页 | 类型：{ctype}"
        )
        parts.append(f"{header}\n{h['text']}")
    return "\n\n---\n\n".join(parts)


class FinancialQAEngine:
    def __init__(self, retriever: Optional[HybridRetriever] = None, model: str = OLLAMA_MODEL) -> None:
        self.retriever = retriever or HybridRetriever()
        self.model = model
        self.ollama_url = OLLAMA_BASE_URL.rstrip("/")
        self.session = requests.Session()
        self.session.trust_env = False  # 避免本机代理软件拦截 127.0.0.1 回环请求

    def check_ollama(self) -> Dict[str, Any]:
        """检查本地 Ollama 服务状态及可用模型。"""
        try:
            resp = self.session.get(f"{self.ollama_url}/api/tags", timeout=5)
            resp.raise_for_status()
            models = [m.get("name", "") for m in resp.json().get("models", [])]
            return {"ok": True, "models": models, "active_model": self.model}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "models": [], "active_model": self.model}

    def answer(
        self,
        question: str,
        top_k: int = DEFAULT_TOP_K,
        mode: str = "hybrid",
        company_filter: Optional[str] = None,
        panoramic_balance: bool = True,
        temperature: float = 0.1,
    ) -> Dict[str, Any]:
        t0 = time.time()
        ret = self.retriever.search(
            query=question,
            top_k=top_k,
            mode=mode,
            company_filter=company_filter,
            panoramic_balance=panoramic_balance,
        )
        t_ret = time.time() - t0
        hits = ret["results"]

        context_text = build_context_block(hits)
        user_prompt = (
            f"【检索到的财报原文与还原表格片段】\n\n{context_text}\n\n"
            f"====================\n"
            f"【用户问题】\n{question}\n\n"
            f"请严格基于上述证据作答，并在对应句子/数据后标注出处编号如 [1]。"
        )

        t_llm_start = time.time()
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_ctx": 12288,
            },
        }
        resp = self.session.post(f"{self.ollama_url}/api/chat", json=payload, timeout=180)
        resp.raise_for_status()
        data = resp.json()
        answer_text = data.get("message", {}).get("content", "").strip()
        t_llm = time.time() - t_llm_start

        citations = [
            {
                "id": idx,
                "chunk_id": h["chunk_id"],
                "company": h["company"],
                "stock_code": h["stock_code"],
                "subsector": h["subsector"],
                "year": h["year"],
                "report_title": h["report_title"],
                "chapter": h["chapter"],
                "page": h["page"],
                "chunk_type": h["chunk_type"],
                "vector_score": h["vector_score"],
                "vector_rank": h["vector_rank"],
                "bm25_score": h["bm25_score"],
                "bm25_rank": h["bm25_rank"],
                "final_score": h["final_score"],
                "text": h["text"],
            }
            for idx, h in enumerate(hits, start=1)
        ]

        return {
            "question": question,
            "answer": answer_text,
            "citations": citations,
            "retrieval": {
                "mode": ret["mode"],
                "strategy": ret["strategy"],
                "mentioned_companies": ret["mentioned_companies"],
                "num_chunks": len(citations),
            },
            "latency": {
                "retrieval_sec": round(t_ret, 3),
                "llm_sec": round(t_llm, 2),
                "total_sec": round(time.time() - t0, 2),
            },
            "model": self.model,
        }
