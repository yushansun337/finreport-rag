"""
Step 4: 10 题自动化评测脚本。
逐题运行本地混合检索 (FAISS + BM25) + Ollama 问答引擎，完整记录：
- 召回了哪些块（chunk_id、公司、章节、页码、类型、向量分/排名、BM25分/排名、综合分、内容片段）
- 生成的答案与出处引用
- 检索与生成耗时
- 针对跨公司全景题，额外记录关闭“跨公司均衡召回”（纯全局 Top-K）时的对照召回分布，用于分析全景题翻车原因
"""
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from src.config import EVAL_DIR
from src.qa_engine import FinancialQAEngine
from src.retriever import HybridRetriever


def run_evaluation(questions_path: Path, output_path: Path) -> None:
    with open(questions_path, "r", encoding="utf-8") as f:
        questions: List[Dict[str, Any]] = json.load(f)

    print(f"加载 {len(questions)} 道评测题，正在初始化混合检索引擎与 Ollama 问答引擎...")
    retriever = HybridRetriever()
    engine = FinancialQAEngine(retriever=retriever)

    ollama_info = engine.check_ollama()
    if not ollama_info.get("ok"):
        raise RuntimeError(f"Ollama 服务不可用：{ollama_info}")
    print(f"Ollama 在线，当前模型：{engine.model}，已安装模型：{ollama_info.get('models')}\n")

    records: List[Dict[str, Any]] = []
    for idx, q in enumerate(questions, start=1):
        qid = q["id"]
        qtext = q["question"]
        qtype = q["category"]
        top_k = q.get("top_k", 8)
        panoramic = q.get("panoramic_balance", True)

        print(f"[{idx:02d}/{len(questions):02d}] {qid} ({qtype}): {qtext}")
        res = engine.answer(
            question=qtext,
            top_k=top_k,
            mode="hybrid",
            panoramic_balance=panoramic,
        )

        # 对跨公司题额外跑一次纯全局 Top-K（不做跨公司均衡）做消融对照，仅记录召回块分布
        global_ablation = None
        if q.get("is_panoramic", False):
            ab = retriever.search(
                query=qtext,
                top_k=top_k,
                mode="hybrid",
                panoramic_balance=False,
            )
            comp_counts: Dict[str, int] = {}
            for h in ab["results"]:
                comp_counts[h["company"]] = comp_counts.get(h["company"], 0) + 1
            global_ablation = {
                "strategy": ab["strategy"],
                "companies_covered": len(comp_counts),
                "company_distribution": comp_counts,
                "top_chunks": [
                    {
                        "rank": h["rank"],
                        "chunk_id": h["chunk_id"],
                        "company": h["company"],
                        "chapter": h["chapter"],
                        "page": h["page"],
                        "chunk_type": h["chunk_type"],
                    }
                    for h in ab["results"]
                ],
            }

        rec = {
            "id": qid,
            "category": qtype,
            "is_panoramic": q.get("is_panoramic", False),
            "question": qtext,
            "ground_truth_notes": q.get("ground_truth", ""),
            "retrieval": res["retrieval"],
            "latency": res["latency"],
            "answer": res["answer"],
            "recalled_chunks": [
                {
                    "id": c["id"],
                    "chunk_id": c["chunk_id"],
                    "company": c["company"],
                    "stock_code": c["stock_code"],
                    "chapter": c["chapter"],
                    "page": c["page"],
                    "chunk_type": c["chunk_type"],
                    "vector_score": c["vector_score"],
                    "vector_rank": c["vector_rank"],
                    "bm25_score": c["bm25_score"],
                    "bm25_rank": c["bm25_rank"],
                    "final_score": c["final_score"],
                    "snippet": c["text"][:400],
                }
                for c in res["citations"]
            ],
            "global_topk_ablation": global_ablation,
        }
        records.append(rec)

        recalled_summary = ", ".join(
            f"[{c['id']}]{c['company']} P.{c['page']}({'表' if c['chunk_type']=='table' else '文'})"
            for c in res["citations"][:6]
        )
        print(f"        策略: {res['retrieval']['strategy']} | 耗时: {res['latency']['total_sec']}s")
        print(f"        召回: {recalled_summary}")
        print(f"        答案预览: {res['answer'][:140].replace(chr(10), ' ')}...\n")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    print(f"评测完成！完整记录已写入：{output_path}")


if __name__ == "__main__":
    run_evaluation(EVAL_DIR / "questions.json", EVAL_DIR / "eval_results.json")
