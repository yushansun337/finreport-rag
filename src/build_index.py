"""
Step 3a: 构建双路索引 —— 本地开源中文向量索引 (FAISS + Ollama GPU bge-m3)
+ 中文分词稀疏索引 (Jieba + BM25Okapi)。
"""
import json
import pickle
import re
import time
from typing import Any, Dict, List

import faiss
import jieba
import numpy as np
import requests
from rank_bm25 import BM25Okapi
from tqdm import tqdm

from src.config import (
    EMBEDDING_MODEL_NAME,
    FINANCIAL_TERMS,
    INDEX_DIR,
    OLLAMA_BASE_URL,
    PARSED_DIR,
)

STOPWORDS = {
    "的", "了", "和", "是", "在", "与", "及", "等", "为", "对", "中", "上", "下",
    "以", "由", "将", "并", "或", "于", "而", "之", "从", "向", "把", "被", "个",
    "年", "月", "日", "元", "公司", "本", "其", "该", "此", "这", "那", "也", "都",
    "就", "有", "无", "不", "未", "已", "可", "能", "应", "需", "如", "若", "则",
}

_JIEBA_INIT = False


def init_jieba() -> None:
    global _JIEBA_INIT
    if _JIEBA_INIT:
        return
    for term in FINANCIAL_TERMS:
        jieba.add_word(term, freq=10000)
    _JIEBA_INIT = True


def tokenize_for_bm25(text: str) -> List[str]:
    """中文分词 + 保留数字/股票代码/英文缩写，过滤标点与高频停用词。"""
    init_jieba()
    text = text.lower()
    text = re.sub(r"[|｜\-—_=*#\[\]()（）【】《》\"'“”‘’，。、；：！？\s]+", " ", text)
    raw_tokens = jieba.lcut_for_search(text)
    tokens: List[str] = []
    for tok in raw_tokens:
        tok = tok.strip()
        if not tok or tok in STOPWORDS:
            continue
        if len(tok) == 1 and not re.match(r"[\u4e00-\u9fff0-9a-z]", tok):
            continue
        tokens.append(tok)
    return tokens


def embed_texts_ollama(
    texts: List[str],
    model: str = EMBEDDING_MODEL_NAME,
    batch_size: int = 32,
    show_progress: bool = False,
) -> np.ndarray:
    """调用本地 Ollama /api/embed 接口批量计算 L2 归一化向量（绕过系统代理）。"""
    session = requests.Session()
    session.trust_env = False
    url = f"{OLLAMA_BASE_URL.rstrip('/')}/api/embed"

    all_vecs: List[np.ndarray] = []
    iterator = range(0, len(texts), batch_size)
    if show_progress:
        iterator = tqdm(iterator, desc=f"Embedding ({model})", unit="batch")

    for start in iterator:
        batch = [t[:3000] for t in texts[start : start + batch_size]]
        resp = session.post(
            url,
            json={"model": model, "input": batch, "truncate": True},
            timeout=120,
        )
        resp.raise_for_status()
        embs = resp.json().get("embeddings", [])
        if len(embs) != len(batch):
            raise RuntimeError(f"Embedding count mismatch: expected {len(batch)}, got {len(embs)}")
        arr = np.asarray(embs, dtype=np.float32)
        # 显式 L2 归一化，使内积严格等价于余弦相似度
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-12)
        arr = arr / norms
        all_vecs.append(arr)

    return np.vstack(all_vecs).astype(np.float32)


def load_chunks() -> List[Dict[str, Any]]:
    chunks_path = PARSED_DIR / "chunks.jsonl"
    if not chunks_path.exists():
        raise FileNotFoundError(f"未找到切块文件 {chunks_path}，请先运行 src/parse_and_chunk.py")
    chunks: List[Dict[str, Any]] = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                chunks.append(json.loads(line))
    return chunks


def main():
    t_start = time.time()
    chunks = load_chunks()
    print(f"[1/4] 已加载 {len(chunks)} 个财报切块。", flush=True)

    # 1. 构建 BM25 稀疏索引
    print("[2/4] 正在进行 jieba 分词并构建 BM25Okapi 索引...", flush=True)
    t_bm25 = time.time()
    tokenized_corpus = [tokenize_for_bm25(ch["search_text"]) for ch in chunks]
    bm25 = BM25Okapi(tokenized_corpus)
    bm25_path = INDEX_DIR / "bm25.pkl"
    with open(bm25_path, "wb") as f:
        pickle.dump(bm25, f)
    print(f"      BM25 索引构建完成并保存至 {bm25_path}（耗时 {time.time() - t_bm25:.1f}s）。", flush=True)

    # 2. 构建 FAISS 稠密向量索引（Ollama 本地 GPU bge-m3）
    print(f"[3/4] 正在调用本地 Ollama 向量模型 {EMBEDDING_MODEL_NAME} 计算 {len(chunks)} 个切块的向量...", flush=True)
    t_vec = time.time()
    texts = [ch["search_text"] for ch in chunks]
    embeddings = embed_texts_ollama(texts, model=EMBEDDING_MODEL_NAME, batch_size=32, show_progress=True)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    faiss_path = INDEX_DIR / "faiss.index"
    emb_path = INDEX_DIR / "embeddings.npy"
    faiss.write_index(index, str(faiss_path))
    np.save(emb_path, embeddings)
    print(f"      FAISS 向量索引构建完成（维度 {dim}，向量数 {index.ntotal}，耗时 {time.time() - t_vec:.1f}s）。", flush=True)

    # 3. 保存轻量元数据
    print("[4/4] 正在保存索引元数据...", flush=True)
    meta_path = INDEX_DIR / "chunks_meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False)

    info = {
        "embedding_model": EMBEDDING_MODEL_NAME,
        "embedding_backend": "ollama_gpu",
        "embedding_dim": int(dim),
        "num_chunks": len(chunks),
        "build_time_sec": round(time.time() - t_start, 2),
    }
    with open(INDEX_DIR / "index_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, ensure_ascii=False, indent=2)

    print(f"\n双路索引（FAISS + BM25）全部构建完成！总耗时 {info['build_time_sec']}s。", flush=True)


if __name__ == "__main__":
    main()
