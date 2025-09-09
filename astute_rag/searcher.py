# -*- coding: utf-8 -*-
"""
Google Custom Search API로 검색 → URL 본문 추출 → 요약
환경변수:
- GOOGLE_CSE_KEY
- GOOGLE_CSE_CX
"""
from typing import List, Dict, Optional
import os, httpx
from bs4 import BeautifulSoup
import trafilatura

def _fetch_url_text(url: str, timeout: float = 12.0) -> str:
    try:
        html = httpx.get(
            url, timeout=timeout, follow_redirects=True,
            headers={"User-Agent": "Mozilla/5.0"}
        ).text
        text = trafilatura.extract(html, favor_recall=True) or ""
        if not text:
            text = BeautifulSoup(html, "html.parser").get_text(" ", strip=True)
        return text[:12000]
    except Exception:
        return ""

def _summarize(llm, question: str, doc_text: str, idx: int) -> str:
    prompt = (
        "Summarize the following document into key facts strictly relevant to the question. "
        "If irrelevant, output 'irrelevant'.\n\n"
        f"Question: {question}\n"
        f"[Doc#{idx} | external]\n{doc_text}\n\nSummary:"
    )
    out = llm.chat([
        {"role": "system", "content": "You summarize to minimal, question-relevant bullets."},
        {"role": "user", "content": prompt}
    ])
    return out.strip()

def google_cse_search(query: str, k: int) -> List[Dict[str, str]]:
    key = os.getenv("GOOGLE_CSE_KEY")
    cx  = os.getenv("GOOGLE_CSE_CX")
    if not key or not cx:
        raise RuntimeError("GOOGLE_CSE_KEY / GOOGLE_CSE_CX가 .env(또는 환경변수)에 없습니다.")

    urls: List[Dict[str, str]] = []
    start = 1
    while len(urls) < k:
        resp = httpx.get(
            "https://www.googleapis.com/customsearch/v1",
            params={"key": key, "cx": cx, "q": query, "start": start},
            timeout=12.0,
        ).json()
        for it in resp.get("items", []):
            urls.append({
                "title": it.get("title", ""),
                "url": it.get("link", ""),
                "snippet": it.get("snippet", "") or it.get("htmlSnippet", ""),
            })
            if len(urls) >= k:
                break
        if "nextPage" not in resp.get("queries", {}):
            break
        start = resp["queries"]["nextPage"][0].get("startIndex", start + 10)
    return urls[:k]

def search_and_fetch_google(llm, question: str, k: int = 6, summarize: bool = True) -> List[Dict[str, str]]:
    """
    반환: 각 문서 dict에
      rank, title, url, snippet, extracted_text, summary 가 포함됨
    """
    items = google_cse_search(question, k)
    results: List[Dict[str, str]] = []
    for i, item in enumerate(items, 1):
        text = _fetch_url_text(item["url"])
        summ = _summarize(llm, question, text, i) if (summarize and text) else ""
        results.append({
            "rank": i,
            "title": item["title"],
            "url": item["url"],
            "snippet": item["snippet"],
            "extracted_text": text,
            "summary": summ,
        })
    return results

def results_to_prompt_docs(results: List[Dict[str, str]]) -> List[str]:
    docs = []
    for r in results:
        body = r["summary"] if r.get("summary") else r.get("extracted_text", "")[:1200]
        docs.append(f"[Doc#{r['rank']} | external] {body}")
    return docs
