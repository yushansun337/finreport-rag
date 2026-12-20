"""
Step 2: PDF 文本提取、表格按行列还原（pdfplumber 精确行列提取 + Markdown 表格 + 表头/单位上下文 + 跨页续表衔接）
以及带元数据（公司、代码、年度、章节、页码、块类型）的智能切块，支持多进程并行加速。
"""
import json
import os
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Dict, List, Optional, Tuple

import pdfplumber
import pymupdf

from src.config import (
    BASE_DIR,
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    MAX_TABLE_CHUNK_SIZE,
    PARSED_DIR,
    RAW_PDF_DIR,
)

# 匹配 A 股年报一级章节标题：支持深交所单行格式与上交所“第X节 \n 标题”双行格式
CHAPTER_SINGLE_RE = re.compile(r"^\s*(第[一二三四五六七八九十]+节)\s*([\u4e00-\u9fff、，与及和（）()]{2,26})\s*$")
CHAPTER_NUM_ONLY_RE = re.compile(r"^\s*(第[一二三四五六七八九十]+节)\s*$")
CHAPTER_TITLE_VALID_RE = re.compile(
    r"(释义|致股东|公司简介|主要财务|管理层讨论|经营情况|公司治理|环境|社会|责任|"
    r"重要事项|股份变动|股东情况|优先股|债券|财务报告|备查文件|董事|监事|高级管理)"
)
# 匹配二级大标题，例如 "一、报告期内公司所处行业情况" 或 "五、近三年主要会计数据和财务指标"
SUBSECTION_RE = re.compile(r"^\s*([一二三四五六七八九十]+、\s*[^\n。；，：]{2,28})\s*$")
PAGE_NUM_RE = re.compile(
    r"^\s*(?:第?\s*\d+\s*页(?:\s*共?\s*\d+\s*页)?|\d+\s*/\s*\d+|\d+)\s*$"
)
UNIT_OR_CAPTION_RE = re.compile(
    r"(单位[:：]|币种[:：]|表\s*\d|主要会计数据|主要财务指标|分季度|非经常性损益|"
    r"主营业务分|研发投入|前五名客户|前五名供应商|存货|资产负债表|利润表|现金流量表|"
    r"股东情况|募集资金|在研项目|员工情况|收入和成本分析)"
)


def clean_cell(val: Any) -> str:
    """清理表格单元格内的换行与多余空白，避免破坏 Markdown 表格结构。"""
    if val is None:
        return ""
    s = str(val).replace("\r", "\n").strip()
    if not s:
        return ""
    s = re.sub(r"(?<=[\u4e00-\u9fff])\n+(?=[\u4e00-\u9fff])", "", s)
    s = re.sub(r"\s*\n+\s*", " ", s)
    s = re.sub(r"\s{2,}", " ", s)
    s = s.replace("|", "｜")
    return s.strip()


def clean_matrix(raw_rows: List[List[Any]]) -> List[List[str]]:
    """按行列清洗二维表格：去除全空行/全空列、修补合并单元格导致的表头空洞。"""
    if not raw_rows:
        return []
    rows = [[clean_cell(c) for c in row] for row in raw_rows]
    rows = [r for r in rows if any(cell != "" for cell in r)]
    if len(rows) < 2:
        return []

    max_cols = max(len(r) for r in rows)
    rows = [r + [""] * (max_cols - len(r)) for r in rows]

    non_empty_cols = [
        c for c in range(max_cols) if any(rows[r][c] != "" for r in range(len(rows)))
    ]
    if len(non_empty_cols) < 2:
        return []
    rows = [[r[c] for c in non_empty_cols] for r in rows]

    # 修补表头中的横向合并空位
    header = rows[0]
    if header[0] == "":
        header[0] = "项目"
    for c in range(1, len(header)):
        if header[c] == "" and header[c - 1] != "":
            if len(rows) > 1 and rows[1][c] != "" and not re.match(r"^-?[\d,.\s%]+$", rows[1][c]):
                header[c] = rows[1][c]
            else:
                header[c] = f"列{c + 1}"

    return rows


def matrix_to_markdown(rows: List[List[str]]) -> Tuple[str, str, List[str]]:
    """将二维行列矩阵还原为标准 Markdown 表格，返回 (header_line, sep_line, data_lines)。"""
    header = rows[0]
    header_line = "| " + " | ".join(header) + " |"
    sep_line = "| " + " | ".join(["---"] * len(header)) + " |"
    data_lines = ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return header_line, sep_line, data_lines


def is_toc_page(text: str) -> bool:
    """判断当前页是否为目录页（避免目录中的多个“第X节”扰乱章节追踪）。"""
    if "目 录" in text[:120] or "目录" in text[:80]:
        return True
    dot_leaders = len(re.findall(r"[.…·]{5,}", text))
    chapter_hits = len(re.findall(r"第[一二三四五六七八九十]+节", text))
    return dot_leaders >= 3 or chapter_hits >= 4


def is_header_or_footer(
    block_bbox: Tuple[float, float, float, float],
    text: str,
    page_height: float,
    company_name: str,
) -> bool:
    """过滤页眉与页脚噪声。"""
    _, y0, _, y1 = block_bbox
    stripped = text.strip()
    if not stripped:
        return True
    if y1 < page_height * 0.065:
        if len(stripped) <= 60 and ("年度报告" in stripped or company_name in stripped or PAGE_NUM_RE.match(stripped)):
            return True
    if y0 > page_height * 0.935:
        if PAGE_NUM_RE.match(stripped) or (len(stripped) <= 40 and ("年度报告" in stripped or company_name in stripped)):
            return True
    return False


def bbox_overlap_ratio(inner: Tuple[float, float, float, float], outer: Tuple[float, float, float, float]) -> float:
    """计算 inner 块落入 outer 表格区域内的面积占比。"""
    ix0 = max(inner[0], outer[0] - 2)
    iy0 = max(inner[1], outer[1] - 2)
    ix1 = min(inner[2], outer[2] + 2)
    iy1 = min(inner[3], outer[3] + 2)
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter_area = (ix1 - ix0) * (iy1 - iy0)
    inner_area = max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1.0)
    return inter_area / inner_area


def extract_table_caption(
    text_blocks: List[Tuple[Tuple[float, float, float, float], str]],
    table_bbox: Tuple[float, float, float, float],
) -> str:
    """提取紧邻表格上方（65pt 范围内）的标题行和金额单位说明（如 '单位：元 币种：人民币'）。"""
    _, ty0, _, _ = table_bbox
    caption_lines: List[str] = []
    for bbox, text in text_blocks:
        _, _, _, by1 = bbox
        gap = ty0 - by1
        if -4 <= gap <= 65:
            lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
            for ln in lines[-3:]:
                if len(ln) <= 95 and (UNIT_OR_CAPTION_RE.search(ln) or len(ln) <= 45):
                    caption_lines.append(ln)
    dedup: List[str] = []
    for ln in caption_lines:
        if ln not in dedup:
            dedup.append(ln)
    return "\n".join(dedup[-3:])


def split_text_chunks(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    """按段落与中文句号边界切分正文文本。"""
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    paragraphs = [p.strip() for p in text.split("\n") if p.strip()]
    chunks: List[str] = []
    current = ""

    for para in paragraphs:
        if len(para) > chunk_size:
            sentences = re.split(r"(?<=[。！？；])", para)
            for sent in sentences:
                sent = sent.strip()
                if not sent:
                    continue
                if len(current) + len(sent) + 1 <= chunk_size:
                    current = f"{current}\n{sent}".strip() if current else sent
                else:
                    if current:
                        chunks.append(current)
                        tail = current[-overlap:] if overlap > 0 else ""
                        current = f"{tail}{sent}".strip()
                    else:
                        for i in range(0, len(sent), chunk_size - overlap):
                            chunks.append(sent[i : i + chunk_size])
                        current = ""
            continue

        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}".strip() if current else para
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap > 0 else ""
                current = f"{tail}\n{para}".strip()
            else:
                current = para

    if current:
        chunks.append(current)
    return chunks


def split_table_chunks(
    caption: str,
    header_line: str,
    sep_line: str,
    data_lines: List[str],
    max_size: int = MAX_TABLE_CHUNK_SIZE,
) -> List[str]:
    """按行切分大表格，每个表格子块均完整保留表标题/单位说明与 Markdown 表头。"""
    prefix_parts = []
    if caption:
        prefix_parts.append(caption)
    prefix_parts.append(header_line)
    prefix_parts.append(sep_line)
    prefix = "\n".join(prefix_parts)

    chunks: List[str] = []
    cur_rows: List[str] = []
    cur_len = len(prefix)

    for row_line in data_lines:
        add_len = len(row_line) + 1
        if cur_rows and cur_len + add_len > max_size:
            chunks.append(prefix + "\n" + "\n".join(cur_rows))
            cur_rows = [row_line]
            cur_len = len(prefix) + add_len
        else:
            cur_rows.append(row_line)
            cur_len += add_len

    if cur_rows:
        chunks.append(prefix + "\n" + "\n".join(cur_rows))
    return chunks


def build_search_text(meta: Dict[str, Any], body: str) -> str:
    """构造带结构化元数据前缀的检索文本。"""
    ctype_label = "表格" if meta["chunk_type"] == "table" else "正文"
    header = (
        f"[公司: {meta['company']} | 代码: {meta['stock_code']} | "
        f"{meta['year']}年年报 | 章节: {meta['chapter']} | 第{meta['page']}页 | {ctype_label}]"
    )
    return f"{header}\n{body}"


def parse_single_pdf(company_info: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    混合使用 PyMuPDF（高速精准正文块与坐标提取）与 pdfplumber（高速精准行列框线表格提取）
    解析单份年报 PDF。
    """
    t0 = time.time()
    pdf_path = BASE_DIR / company_info["local_path"]
    code = company_info["code"]
    company = company_info["name"]
    year = company_info["year"]
    report_title = company_info["report_title"]
    subsector = company_info.get("subsector", "")

    fitz_doc = pymupdf.open(str(pdf_path))
    plumber_doc = pdfplumber.open(str(pdf_path))
    num_pages = len(fitz_doc)

    current_chapter = "封面与重要提示"
    current_sub = ""
    prev_table_context: Optional[Tuple[int, str, str, str]] = None

    all_chunks: List[Dict[str, Any]] = []
    text_chunk_count = 0
    table_chunk_count = 0
    raw_table_count = 0

    for page_idx in range(num_pages):
        page_num = page_idx + 1
        f_page = fitz_doc[page_idx]
        p_page = plumber_doc.pages[page_idx]
        page_h = float(f_page.rect.height)

        # 1. PyMuPDF 提取全部文本块（极速）
        raw_blocks = f_page.get_text("blocks")
        text_blocks: List[Tuple[Tuple[float, float, float, float], str]] = []
        for b in raw_blocks:
            if b[6] != 0:
                continue
            bbox = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
            txt = b[4].strip()
            if not txt:
                continue
            if is_header_or_footer(bbox, txt, page_h, company):
                continue
            text_blocks.append((bbox, txt))
        text_blocks.sort(key=lambda item: (round(item[0][1], 1), round(item[0][0], 1)))

        full_page_text = "\n".join(t for _, t in text_blocks)
        toc_flag = is_toc_page(full_page_text)

        # 2. 更新章节追踪器（跳过目录页，兼容深交所单行与上交所双行章节标题）
        if not toc_flag:
            page_lines = [
                ln.strip()
                for _, blk_txt in text_blocks
                for ln in blk_txt.splitlines()
                if ln.strip()
            ]
            line_i = 0
            while line_i < len(page_lines):
                ln_s = page_lines[line_i]
                # 情况 A：单行 "第三节 管理层讨论与分析"
                m_single = CHAPTER_SINGLE_RE.match(ln_s)
                if m_single and CHAPTER_TITLE_VALID_RE.search(m_single.group(2)):
                    current_chapter = f"{m_single.group(1)} {m_single.group(2).strip()}"
                    current_sub = ""
                    line_i += 1
                    continue
                # 情况 B：上交所双行 "第三节" + 下一行 "管理层讨论与分析"
                m_num = CHAPTER_NUM_ONLY_RE.match(ln_s)
                if m_num and line_i + 1 < len(page_lines):
                    next_ln = page_lines[line_i + 1]
                    if len(next_ln) <= 28 and CHAPTER_TITLE_VALID_RE.search(next_ln):
                        current_chapter = f"{m_num.group(1)} {next_ln}"
                        current_sub = ""
                        line_i += 2
                        continue
                # 二级标题（跳过句末带标点或超长的正文句子）
                m_sub = SUBSECTION_RE.match(ln_s)
                if m_sub and current_chapter != "封面与重要提示":
                    sub_cand = m_sub.group(1).strip()
                    if len(sub_cand) <= 30 and not re.search(r"[。；：]$", sub_cand):
                        current_sub = sub_cand
                line_i += 1

        chapter_display = (
            f"{current_chapter} > {current_sub}" if current_sub else current_chapter
        )

        # 3. pdfplumber 检测表格并按行列还原（跳过明显不含框线的纯正文页进一步加速）
        table_bboxes: List[Tuple[float, float, float, float]] = []
        page_tables: List[Tuple[Tuple[float, float, float, float], str, str, str, List[str]]] = []
        page_last_table_ctx: Optional[Tuple[int, str, str, str]] = None

        if not toc_flag:
            try:
                detected_tables = p_page.find_tables() or []
            except Exception:
                detected_tables = []

            for tbl in detected_tables:
                bbox = tuple(float(v) for v in tbl.bbox)
                try:
                    raw_matrix = tbl.extract()
                except Exception:
                    continue
                rows = clean_matrix(raw_matrix)
                if not rows or len(rows) < 2:
                    continue

                table_bboxes.append(bbox)
                raw_table_count += 1
                ncols = len(rows[0])
                caption = extract_table_caption(text_blocks, bbox)
                header_line, sep_line, data_lines = matrix_to_markdown(rows)

                # 跨页续表检测：页顶紧接、无新表题、列数一致且首行含数据
                if (
                    prev_table_context is not None
                    and bbox[1] < page_h * 0.16
                    and not caption
                    and ncols == prev_table_context[0]
                    and any(re.search(r"\d", cell) for cell in rows[0][1:])
                ):
                    _, prev_caption, prev_header, prev_sep = prev_table_context
                    first_as_data = "| " + " | ".join(rows[0]) + " |"
                    caption = f"{prev_caption}（续表）" if prev_caption else "（续表）"
                    header_line = prev_header
                    sep_line = prev_sep
                    data_lines = [first_as_data] + data_lines

                page_tables.append((bbox, caption, header_line, sep_line, data_lines))
                if bbox[3] > page_h * 0.72:
                    page_last_table_ctx = (ncols, caption.replace("（续表）", ""), header_line, sep_line)

        prev_table_context = page_last_table_ctx

        # 4. 提取表格区域外的正文文本块
        non_table_texts: List[str] = []
        for bbox, txt in text_blocks:
            in_table = any(bbox_overlap_ratio(bbox, tb) >= 0.35 for tb in table_bboxes)
            if not in_table:
                cleaned_blk = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", txt)
                non_table_texts.append(cleaned_blk)

        # 5. 生成当前页正文切块
        page_body = "\n".join(non_table_texts).strip()
        if page_body and not toc_flag:
            t_chunks = split_text_chunks(page_body, CHUNK_SIZE, CHUNK_OVERLAP)
            for idx, chunk_text in enumerate(t_chunks, start=1):
                if len(chunk_text.strip()) < 25:
                    continue
                meta = {
                    "chunk_id": f"{code}_p{page_num:03d}_x{idx:02d}",
                    "company": company,
                    "stock_code": code,
                    "subsector": subsector,
                    "year": year,
                    "report_title": report_title,
                    "chapter": chapter_display,
                    "page": page_num,
                    "chunk_type": "text",
                    "text": chunk_text,
                }
                meta["search_text"] = build_search_text(meta, chunk_text)
                all_chunks.append(meta)
                text_chunk_count += 1

        # 6. 生成当前页表格切块
        for t_idx, (_, caption, header_line, sep_line, data_lines) in enumerate(page_tables, start=1):
            tbl_chunks = split_table_chunks(caption, header_line, sep_line, data_lines, MAX_TABLE_CHUNK_SIZE)
            for sub_idx, tbl_md in enumerate(tbl_chunks, start=1):
                suffix = f"_{sub_idx}" if len(tbl_chunks) > 1 else ""
                meta = {
                    "chunk_id": f"{code}_p{page_num:03d}_t{t_idx:02d}{suffix}",
                    "company": company,
                    "stock_code": code,
                    "subsector": subsector,
                    "year": year,
                    "report_title": report_title,
                    "chapter": chapter_display,
                    "page": page_num,
                    "chunk_type": "table",
                    "text": tbl_md,
                }
                meta["search_text"] = build_search_text(meta, tbl_md)
                all_chunks.append(meta)
                table_chunk_count += 1

        # 释放 pdfplumber 单页缓存，防止多进程高内存占用
        p_page.flush_cache()

    plumber_doc.close()
    fitz_doc.close()

    elapsed = round(time.time() - t0, 2)
    stats = {
        "code": code,
        "company": company,
        "year": year,
        "pages": num_pages,
        "raw_tables": raw_table_count,
        "text_chunks": text_chunk_count,
        "table_chunks": table_chunk_count,
        "total_chunks": text_chunk_count + table_chunk_count,
        "elapsed_sec": elapsed,
    }
    return all_chunks, stats


def main():
    t_all = time.time()
    manifest_path = RAW_PDF_DIR / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"请先运行 src/download_reports.py 生成 {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    workers = min(6, max(1, (os.cpu_count() or 4) - 1))
    print(f"启动 {workers} 进程并行解析 {len(manifest)} 份年报 PDF（pdfplumber 表格行列还原 + PyMuPDF 正文提取）...\n", flush=True)

    results_by_code: Dict[str, Tuple[List[Dict[str, Any]], Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        future_map = {ex.submit(parse_single_pdf, item): item for item in manifest}
        done_cnt = 0
        for fut in as_completed(future_map):
            item = future_map[fut]
            chunks, stats = fut.result()
            results_by_code[item["code"]] = (chunks, stats)
            done_cnt += 1
            print(
                f"[{done_cnt:02d}/{len(manifest):02d}] {stats['company']}({stats['code']}) 完成："
                f"{stats['pages']} 页 | 表格 {stats['raw_tables']} 个 | "
                f"切块 {stats['total_chunks']}（正文 {stats['text_chunks']} + 表格 {stats['table_chunks']}）| {stats['elapsed_sec']}s",
                flush=True,
            )

    chunks_path = PARSED_DIR / "chunks.jsonl"
    stats_path = PARSED_DIR / "parse_stats.json"

    all_stats: List[Dict[str, Any]] = []
    total_chunks = 0
    total_tables = 0
    total_pages = 0

    with open(chunks_path, "w", encoding="utf-8") as out_f:
        for item in manifest:
            chunks, stats = results_by_code[item["code"]]
            for ch in chunks:
                out_f.write(json.dumps(ch, ensure_ascii=False) + "\n")
            all_stats.append(stats)
            total_chunks += stats["total_chunks"]
            total_tables += stats["table_chunks"]
            total_pages += stats["pages"]

    summary = {
        "companies": len(manifest),
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "total_table_chunks": total_tables,
        "total_text_chunks": total_chunks - total_tables,
        "total_elapsed_sec": round(time.time() - t_all, 2),
        "per_company": all_stats,
    }
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(
        f"\n全部 12 份年报解析完成！共处理 {total_pages} 页，生成 {total_chunks} 个切块"
        f"（正文 {total_chunks - total_tables} + 表格 {total_tables}），总耗时 {summary['total_elapsed_sec']}s。"
    )
    print(f"输出文件：{chunks_path}")


if __name__ == "__main__":
    main()
