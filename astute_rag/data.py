import re
from typing import Any, Dict, List, Optional
from datasets import load_dataset
from .webfetch import fetch_url_text, summarize_for_question

# sealQA 테스트용
# 삭제해도 astute는 돌아감

def load_sealqa(subset: str, limit: int | None):
    ds = load_dataset("vtllms/sealqa", name=subset, split="test")
    if limit and limit > 0:
        ds = ds.select(range(min(limit, len(ds))))
    return ds

def _collect_from_longseal(row: Dict[str,Any]) -> List[str]:
    for key in ["20_docs","30_docs","12_docs"]:
        if key in row and row[key]:
            raw = row[key]
            out = []
            for item in raw:
                if isinstance(item, str):
                    out.append(item)
                elif isinstance(item, dict):
                    out.append(" ".join([str(v) for v in item.values() if isinstance(v,str)]))
            return out
    return []

def extract_external_docs(row: Dict[str, Any], subset: str, k: int,
                          fetch_urls: bool, llm, question: str,
                          summarize_ext: bool = True) -> List[str]:
    docs: List[str] = []

    if subset == "longseal":
        docs = _collect_from_longseal(row)

    if not docs and "search_results" in row and row["search_results"]:
        sr = row["search_results"]
        if isinstance(sr, list):
            for item in sr:
                if isinstance(item, dict):
                    t = item.get("title","")
                    s = item.get("snippet","") or item.get("content","")
                    docs.append((t+" "+s).strip())
                elif isinstance(item, str):
                    docs.append(item.strip())

    if fetch_urls and "urls" in row and row["urls"]:
        for u in row["urls"]:
            if isinstance(u, str):
                text = fetch_url_text(u)
                if text:
                    docs.append(text)

    cleaned = [re.sub(r"\s+"," ", d).strip() for d in docs if isinstance(d,str) and d.strip()]
    cleaned = cleaned[:max(1,k)]

    summarized = []
    for i, dc in enumerate(cleaned, 1):
        if summarize_ext and llm is not None:
            summarized.append(summarize_for_question(llm, question, dc, "external", i))
        else:
            summarized.append(f"[Doc#{i} | external] {dc[:1200]}")
    return summarized
