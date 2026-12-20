"""
Step 3b: 向量 (FAISS) + BM25 混合检索引擎（Reciprocal Rank Fusion）。
支持：
- 三种检索模式切换：hybrid / vector / bm25
- 显式公司过滤、多公司定向对比均衡召回、跨公司全景均衡召回
- 完整返回每条证据块的向量分/排名、BM25分/排名与 RRF 融合得分，便于溯源与评测分析
"""
import json
import pickle
import re
from typing import Any, Dict, List, Optional, Tuple

import faiss
import numpy as np

from src.build_index import embed_texts_ollama, tokenize_for_bm25
from src.config import (
    BGE_QUERY_INSTRUCTION,
    COMPANIES,
    DEFAULT_BM25_WEIGHT,
    DEFAULT_TOP_K,
    DEFAULT_VECTOR_WEIGHT,
    EMBEDDING_MODEL_NAME,
    INDEX_DIR,
    RRF_K,
)

PANORAMIC_KEYWORDS = [
    "12家", "十二家", "所有公司", "全部公司", "各家公司", "各公司",
    "哪几家", "哪些公司", "全行业", "行业内", "汇总", "排名", "排行",
    "最高", "最低", "前几", "第一", "亏损", "普遍", "对比全部",
]


class HybridRetriever:
    def __init__(self) -> None:
        self.meta_path = INDEX_DIR / "chunks_meta.json"
        self.faiss_path = INDEX_DIR / "faiss.index"
        self.bm25_path = INDEX_DIR / "bm25.pkl"
        self.info_path = INDEX_DIR / "index_info.json"

        if not (self.meta_path.exists() and self.faiss_path.exists() and self.bm25_path.exists()):
            raise FileNotFoundError("索引文件缺失，请先运行 src/build_index.py 构建双路索引。")

        with open(self.meta_path, "r", encoding="utf-8") as f:
            self.chunks: List[Dict[str, Any]] = json.load(f)

        self.faiss_index = faiss.read_index(str(self.faiss_path))
        with open(self.bm25_path, "rb") as f:
            self.bm25 = pickle.load(f)

        self.index_info: Dict[str, Any] = {}
        if self.info_path.exists():
            with open(self.info_path, "r", encoding="utf-8") as f:
                self.index_info = json.load(f)

        self.embedding_model = EMBEDDING_MODEL_NAME

        # 建立公司名 -> 切块索引集合，便于快速过滤与跨公司均衡召回
        self.company_to_indices: Dict[str, List[int]] = {}
        for idx, ch in enumerate(self.chunks):
            self.company_to_indices.setdefault(ch["company"], []).append(idx)

        self.all_companies = sorted(self.company_to_indices.keys())

    def detect_mentioned_companies(self, query: str) -> List[str]:
        """从用户问题中识别显式提及的公司名单。"""
        found: List[str] = []
        for comp in COMPANIES:
            for alias in comp["aliases"]:
                if alias in query:
                    if comp["name"] not in found:
                        found.append(comp["name"])
                    break
        return found

    def is_panoramic_query(self, query: str, mentioned_companies: List[str]) -> bool:
        """判断是否为跨全库多家公司的全景类问题。"""
        if len(mentioned_companies) >= 2:
            return True
        if len(mentioned_companies) == 0 and any(kw in query for kw in PANORAMIC_KEYWORDS):
            return True
        return False

    def _compute_all_scores(self, query: str) -> Tuple[np.ndarray, np.ndarray]:
        """计算 query 与全库所有切块的向量余弦相似度以及 BM25 得分。"""
        q_vec = embed_texts_ollama([BGE_QUERY_INSTRUCTION + query], model=self.embedding_model, batch_size=1)

        # 用 FAISS 取全库或 Top-N 精确相似度；这里全库约 1~2 万块，直接搜全库确保任意过滤不漏召
        n_total = len(self.chunks)
        vec_scores_raw, vec_ids = self.faiss_index.search(q_vec, n_total)
        vec_scores = np.zeros(n_total, dtype=np.float32)
        vec_scores[vec_ids[0]] = vec_scores_raw[0]

        q_tokens = tokenize_for_bm25(query)
        if q_tokens:
            bm25_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        else:
            bm25_scores = np.zeros(n_total, dtype=np.float32)

        return vec_scores, bm25_scores

    def _rank_subset(
        self,
        candidate_indices: List[int],
        vec_scores: np.ndarray,
        bm25_scores: np.ndarray,
        mode: str,
        top_k: int,
        vector_weight: float,
        bm25_weight: float,
    ) -> List[Dict[str, Any]]:
        """在指定候选子集内执行向量/BM25/RRF混合排序。"""
        if not candidate_indices:
            return []

        cand_arr = np.asarray(candidate_indices, dtype=np.int64)
        sub_vec = vec_scores[cand_arr]
        sub_bm25 = bm25_scores[cand_arr]

        vec_order = np.argsort(-sub_vec)
        bm25_order = np.argsort(-sub_bm25)

        vec_rank_map = {int(cand_arr[pos]): rank + 1 for rank, pos in enumerate(vec_order)}
        bm25_rank_map = {int(cand_arr[pos]): rank + 1 for rank, pos in enumerate(bm25_order)}

        scored: List[Tuple[float, int]] = []
        for idx in candidate_indices:
            v_score = float(vec_scores[idx])
            b_score = float(bm25_scores[idx])
            v_rank = vec_rank_map[idx]
            b_rank = bm25_rank_map[idx]

            if mode == "vector":
                final = v_score
            elif mode == "bm25":
                final = b_score
            else:
                # 仅对 BM25 > 0 的切块计入稀疏倒数排名，避免零匹配噪声扰乱 RRF
                bm25_rrf = (1.0 / (RRF_K + b_rank)) if b_score > 0 else 0.0
                vec_rrf = 1.0 / (RRF_K + v_rank)
                final = vector_weight * vec_rrf + bm25_weight * bm25_rrf
            scored.append((final, idx))

        scored.sort(key=lambda x: x[0], reverse=True)
        results: List[Dict[str, Any]] = []
        for final_rank, (final_score, idx) in enumerate(scored[:top_k], start=1):
            ch = self.chunks[idx]
            results.append({
                "rank": final_rank,
                "chunk_id": ch["chunk_id"],
                "company": ch["company"],
                "stock_code": ch["stock_code"],
                "subsector": ch.get("subsector", ""),
                "year": ch["year"],
                "report_title": ch["report_title"],
                "chapter": ch["chapter"],
                "page": ch["page"],
                "chunk_type": ch["chunk_type"],
                "text": ch["text"],
                "vector_score": round(float(vec_scores[idx]), 4),
                "vector_rank": int(vec_rank_map[idx]),
                "bm25_score": round(float(bm25_scores[idx]), 4),
                "bm25_rank": int(bm25_rank_map[idx]),
                "final_score": round(float(final_score), 6),
            })
        return results

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        mode: str = "hybrid",
        company_filter: Optional[str] = None,
        vector_weight: float = DEFAULT_VECTOR_WEIGHT,
        bm25_weight: float = DEFAULT_BM25_WEIGHT,
        panoramic_balance: bool = True,
    ) -> Dict[str, Any]:
        """
        执行检索并返回带策略说明的结果字典：
        - 若指定 company_filter，则只在该公司内检索
        - 若问题点名 1 家公司，自动过滤到该公司
        - 若问题点名 2~5 家公司且 panoramic_balance=True，则为每家被点名公司均衡分配名额
        - 若问题为全行业全景题且 panoramic_balance=True，则遍历 12 家公司各取最相关切块，避免单家公司霸屏
        """
        vec_scores, bm25_scores = self._compute_all_scores(query)
        mentioned = self.detect_mentioned_companies(query)
        strategy = "global"

        if company_filter and company_filter in self.company_to_indices:
            strategy = f"explicit_filter:{company_filter}"
            candidates = self.company_to_indices[company_filter]
            hits = self._rank_subset(candidates, vec_scores, bm25_scores, mode, top_k, vector_weight, bm25_weight)
        elif len(mentioned) == 1:
            target = mentioned[0]
            strategy = f"auto_company:{target}"
            candidates = self.company_to_indices.get(target, list(range(len(self.chunks))))
            hits = self._rank_subset(candidates, vec_scores, bm25_scores, mode, top_k, vector_weight, bm25_weight)
        elif 2 <= len(mentioned) <= 6 and panoramic_balance:
            strategy = f"multi_company_balanced:{','.join(mentioned)}"
            per_comp = max(2, (top_k + len(mentioned) - 1) // len(mentioned))
            merged: List[Dict[str, Any]] = []
            for comp in mentioned:
                cands = self.company_to_indices.get(comp, [])
                merged.extend(
                    self._rank_subset(cands, vec_scores, bm25_scores, mode, per_comp, vector_weight, bm25_weight)
                )
            # 按每家公司轮转重排，保证结果里每家都靠前出现
            merged.sort(key=lambda x: (x["rank"], -x["final_score"]))
            hits = merged[: max(top_k, len(mentioned) * 2)]
            for i, h in enumerate(hits, start=1):
                h["rank"] = i
        elif panoramic_balance and self.is_panoramic_query(query, mentioned):
            strategy = "panoramic_12_companies_balanced"
            per_comp = 1 if top_k <= 12 else 2
            merged = []
            for comp in self.all_companies:
                cands = self.company_to_indices[comp]
                merged.extend(
                    self._rank_subset(cands, vec_scores, bm25_scores, mode, per_comp, vector_weight, bm25_weight)
                )
            merged.sort(key=lambda x: -x["final_score"])
            hits = merged[: max(top_k, len(self.all_companies))]
            for i, h in enumerate(hits, start=1):
                h["rank"] = i
        else:
            candidates = list(range(len(self.chunks)))
            hits = self._rank_subset(candidates, vec_scores, bm25_scores, mode, top_k, vector_weight, bm25_weight)

        return {
            "query": query,
            "mode": mode,
            "strategy": strategy,
            "mentioned_companies": mentioned,
            "results": hits,
        }
