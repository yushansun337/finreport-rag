"""
Step 1: 从巨潮资讯 (cninfo.com.cn) 下载 12 家半导体 / AI 算力公司年报全文 PDF。
自动查询 orgId，按目标报告年度（优先最新统一年度，如 2024 年年度报告，若 2025 已全部披露则优先 2025）
严格筛选正式年报全文（排除摘要、英文版、修订说明、审计报告等），保存 manifest.json。
"""
import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from src.config import COMPANIES, RAW_PDF_DIR

CNINFO_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
    "Origin": "http://www.cninfo.com.cn",
    "Accept": "application/json, text/javascript, */*; q=0.01",
    "X-Requested-With": "XMLHttpRequest",
}

EXCLUDE_KEYWORDS = [
    "摘要", "英文", "更正", "修订说明", "补充", "取消", "提示性",
    "审计报告", "财务报告", "内控", "社会责任", "可持续发展", "ESG",
    "半年度", "一季度", "三季度", "业绩快报", "业绩预告", "问询函",
]


def fetch_stock_org_map(session: requests.Session) -> Dict[str, Dict[str, str]]:
    """拉取巨潮全量 A 股 stock -> orgId 映射表。"""
    url = "http://www.cninfo.com.cn/new/data/szse_stock.json"
    resp = session.get(url, headers=CNINFO_HEADERS, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    mapping: Dict[str, Dict[str, str]] = {}
    for item in data.get("stockList", []):
        code = str(item.get("code", "")).strip()
        if code:
            mapping[code] = {
                "orgId": str(item.get("orgId", "")),
                "zwjc": str(item.get("zwjc", "")),
                "category": str(item.get("category", "")),
            }
    return mapping


def lookup_org_id_fallback(session: requests.Session, code: str) -> Optional[str]:
    """当静态映射表中缺少某公司时，调用巨潮搜索接口查询 orgId。"""
    url = "http://www.cninfo.com.cn/new/information/topSearch/query"
    resp = session.post(url, data={"keyWord": code, "maxNum": 10}, headers=CNINFO_HEADERS, timeout=15)
    resp.raise_for_status()
    items = resp.json()
    for item in items:
        if str(item.get("code", "")).strip() == code:
            return str(item.get("orgId", ""))
    return None


def is_valid_full_annual_report(title: str, target_year: Optional[int] = None) -> bool:
    """判断公告标题是否为正式年度报告全文。"""
    clean = re.sub(r"<[^>]+>", "", title).strip()
    if "年度报告" not in clean and "年报" not in clean:
        return False
    for kw in EXCLUDE_KEYWORDS:
        if kw in clean:
            return False
    if target_year is not None:
        if f"{target_year}年年度报告" not in clean and f"{target_year} 年度报告" not in clean and f"{target_year}年度报告" not in clean:
            return False
    return True


def extract_report_year(title: str) -> Optional[int]:
    m = re.search(r"(20\d{2})\s*年?\s*年度报告", title)
    if m:
        return int(m.group(1))
    return None


def query_annual_reports(
    session: requests.Session,
    code: str,
    org_id: str,
    exchange: str,
    target_year: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """查询公司年度报告公告列表。"""
    url = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
    column = "sse" if exchange == "sse" else "szse"
    plate = "sh" if exchange == "sse" else "sz"
    payload = {
        "pageNum": 1,
        "pageSize": 30,
        "column": column,
        "tabName": "fulltext",
        "plate": plate,
        "stock": f"{code},{org_id}",
        "searchkey": f"{target_year}年年度报告" if target_year else "年度报告",
        "secid": "",
        "category": "category_ndbg_szsh",
        "trade": "",
        "seDate": "2023-01-01~2026-12-31",
        "sortName": "time",
        "sortType": "desc",
        "isHLtitle": "false",
    }
    resp = session.post(url, data=payload, headers=CNINFO_HEADERS, timeout=20)
    resp.raise_for_status()
    data = resp.json()
    anns = data.get("announcements") or []

    candidates: List[Dict[str, Any]] = []
    for ann in anns:
        title = re.sub(r"<[^>]+>", "", str(ann.get("announcementTitle", ""))).strip()
        adj_url = str(ann.get("adjunctUrl", "")).strip()
        if not adj_url.lower().endswith(".pdf"):
            continue
        if not is_valid_full_annual_report(title, target_year=target_year):
            continue
        year = extract_report_year(title)
        if year is None:
            continue
        # 优先正文（不含“修订版”或最新更新版），按公告时间降序
        candidates.append({
            "title": title,
            "year": year,
            "adjunctUrl": adj_url,
            "pdf_url": f"https://static.cninfo.com.cn/{adj_url.lstrip('/')}",
            "announcementTime": ann.get("announcementTime"),
            "secName": ann.get("secName", ""),
        })
    # 按年度降序，同年度按公告时间降序（如果出过更新版则取最新）
    candidates.sort(key=lambda x: (x["year"], x["announcementTime"] or 0), reverse=True)
    return candidates


def download_pdf(session: requests.Session, url: str, dest: Path) -> int:
    """下载 PDF 并校验 PDF 魔数和文件大小。"""
    with session.get(url, headers=CNINFO_HEADERS, stream=True, timeout=60) as r:
        r.raise_for_status()
        tmp_path = dest.with_suffix(".pdf.tmp")
        size = 0
        with open(tmp_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
                    size += len(chunk)
    with open(tmp_path, "rb") as f:
        header = f.read(5)
    if header != b"%PDF-":
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded file from {url} is not a valid PDF (header={header!r})")
    if size < 100_000:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(f"Downloaded PDF too small ({size} bytes), likely not a full annual report.")
    tmp_path.replace(dest)
    return size


def main():
    parser = argparse.ArgumentParser(description="Download A-share semiconductor annual reports from cninfo.")
    parser.add_argument("--year", type=int, default=None, help="Target fiscal year (e.g., 2024 or 2025). Default: auto-select latest unified year.")
    parser.add_argument("--force", action="store_true", help="Re-download even if PDF already exists.")
    args = parser.parse_args()

    session = requests.Session()
    print("[1/3] 正在获取巨潮资讯 A 股公司 orgId 映射表...")
    org_map = fetch_stock_org_map(session)
    print(f"      成功加载 {len(org_map)} 家上市公司映射。")

    # 先查询所有公司的候选年报，以便统一报告年度
    print("[2/3] 正在检索 12 家半导体/AI 算力公司年报全文...")
    company_candidates: Dict[str, List[Dict[str, Any]]] = {}
    org_ids: Dict[str, str] = {}

    for comp in COMPANIES:
        code = comp["code"]
        name = comp["name"]
        org_id = org_map.get(code, {}).get("orgId")
        if not org_id:
            org_id = lookup_org_id_fallback(session, code)
        if not org_id:
            raise RuntimeError(f"无法找到 {name}({code}) 的巨潮 orgId")
        org_ids[code] = org_id

        cands = query_annual_reports(session, code, org_id, comp["exchange"], target_year=args.year)
        if not cands and args.year is not None:
            # 回退不限年份查询
            cands = query_annual_reports(session, code, org_id, comp["exchange"], target_year=None)
        company_candidates[code] = cands
        years = sorted({c["year"] for c in cands}, reverse=True)
        print(f"      {name}({code}): 找到 {len(cands)} 份候选年报，覆盖年份 {years}")
        time.sleep(0.35)

    # 选择所有 12 家公司都拥有的最新年份，确保跨公司对比口径一致
    if args.year is not None:
        chosen_year = args.year
    else:
        year_sets = [set(c["year"] for c in cands) for cands in company_candidates.values() if cands]
        common_years = set.intersection(*year_sets) if year_sets else set()
        if common_years:
            chosen_year = max(common_years)
        else:
            chosen_year = max(c["year"] for cands in company_candidates.values() for c in cands)
    print(f"\n[3/3] 选定统一报告年度：{chosen_year} 年年度报告，开始下载...")

    manifest: List[Dict[str, Any]] = []
    for comp in COMPANIES:
        code = comp["code"]
        name = comp["name"]
        cands = company_candidates[code]
        picked = next((c for c in cands if c["year"] == chosen_year), None)
        if not picked and cands:
            picked = cands[0]
        if not picked:
            raise RuntimeError(f"未能找到 {name}({code}) 的年报全文！")

        pdf_filename = f"{code}_{name}_{picked['year']}年年度报告.pdf"
        pdf_path = RAW_PDF_DIR / pdf_filename

        if pdf_path.exists() and pdf_path.stat().st_size > 100_000 and not args.force:
            file_size = pdf_path.stat().st_size
            print(f"  [跳过已存在] {pdf_filename} ({file_size / 1024 / 1024:.2f} MB)")
        else:
            print(f"  [下载中] {pdf_filename} <- {picked['pdf_url']}")
            file_size = download_pdf(session, picked["pdf_url"], pdf_path)
            print(f"           完成 ({file_size / 1024 / 1024:.2f} MB)")
            time.sleep(0.4)

        manifest.append({
            "code": code,
            "name": name,
            "sec_name": picked.get("secName", name),
            "aliases": comp["aliases"],
            "exchange": comp["exchange"],
            "subsector": comp["subsector"],
            "year": picked["year"],
            "report_title": picked["title"],
            "pdf_url": picked["pdf_url"],
            "local_path": str(pdf_path.relative_to(RAW_PDF_DIR.parent.parent)).replace("\\", "/"),
            "file_size_bytes": file_size,
        })

    manifest_path = RAW_PDF_DIR / "manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"\n全部 {len(manifest)} 份年报全文下载完成！清单已保存至：{manifest_path}")


if __name__ == "__main__":
    main()
