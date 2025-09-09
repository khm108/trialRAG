from __future__ import annotations
import os
from typing import List, Dict, Any, Optional, Tuple

import requests
from bs4 import BeautifulSoup

from ..utils.dates import (
    date_from_url,
    extract_best_date_from_html,
    norm_date,
    DATE_META_KEYS,
)


class GoogleCSE:
    def __init__(self, api_key: Optional[str] = None, cx: Optional[str] = None, timeout: int = 12):
        self.api_key = api_key or os.environ.get("GOOGLE_CSE_KEY")
        self.cx = cx or os.environ.get("GOOGLE_CSE_CX")
        self.timeout = timeout
        if not self.api_key or not self.cx:
            raise RuntimeError("GoogleCSE requires GOOGLE_CSE_KEY and GOOGLE_CSE_CX.")

    def search(self, query: str, num: int = 6) -> List[Dict[str, Any]]:
        url = "https://www.googleapis.com/customsearch/v1"
        params = {"key": self.api_key, "cx": self.cx, "q": query, "num": max(1, min(num, 10))}
        r = requests.get(url, params=params, timeout=self.timeout)
        r.raise_for_status()
        

        data = r.json()

        # print("==검색결과==")
        # print(data)

        return data.get("items", [])


def fetch_url_date(url: str, timeout: int = 10) -> Optional[str]:
    """Try to extract a normalized yyyy-mm-dd date from URL or its HTML metadata."""
    pat = date_from_url(url)
    if pat:
        return pat
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (TrialRAG/1.0)"})
        if r.status_code >= 400:
            return None
        return extract_best_date_from_html(r.text)
    except Exception:
        return None


def _fetch_title(url: str, timeout: int = 8) -> str:
    """Fetch <title> text as a fallback source title. Returns URL if failed."""
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0 (TrialRAG/1.0)"})
        if r.status_code >= 400:
            return url
        soup = BeautifulSoup(r.text, "html.parser")
        t = soup.find("title")
        if t and t.text.strip():
            return t.text.strip()
    except Exception:
        pass
    return url


def pack_cse_results(
    items: List[Dict[str, Any]],
    max_fetch: int = 6,
    fetch_html: bool = True,
    per_url_timeout: int = 8,
) -> Tuple[List[Dict[str, Any]], str]:
    """Pack Google CSE items into (list-of-dicts, pretty-text-block)."""
    packed: List[Dict[str, Any]] = []
    lines: List[str] = []
    lower_keys = [dk.lower() for dk in DATE_META_KEYS]

    for i, it in enumerate(items[:max_fetch], start=1):
        url = it.get("link") or it.get("url") or ""
        title = it.get("title") or it.get("name") or "(no title)"
        date_norm = None

        pagemap = it.get("pagemap") or {}
        metatags = pagemap.get("metatags") or []
        for mt in metatags:
            if not isinstance(mt, dict):
                continue
            for k, v in mt.items():
                if str(k).lower() in lower_keys:
                    date_norm = norm_date(str(v))
                    if date_norm:
                        break
            if date_norm:
                break

        if not date_norm and fetch_html and url:
            date_norm = fetch_url_date(url, timeout=per_url_timeout)

        packed.append(
            {
                "rank": i,
                "title": title,
                "url": url,
                "snippet": it.get("snippet", ""),
                "date": date_norm or "",
            }
        )
        lines.append(
            f"[{i}] {title}\nURL: {url}\nDATE: {date_norm or '(unknown)'}\nSNIPPET: {it.get('snippet', '')}\n"
        )
    return packed, "\n".join(lines)


def pack_urls_as_results(
    urls: List[str],
    fetch_html: bool = True,
    per_url_timeout: int = 8,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Build a search-results-like block from a given URL list (e.g., SealQA URLs).
    For each URL, try to obtain title and normalized date yyyy-mm-dd.
    """
    packed: List[Dict[str, Any]] = []
    lines: List[str] = []

    for i, url in enumerate(urls, start=1):
        title = _fetch_title(url, timeout=per_url_timeout) if fetch_html else url
        date_norm = fetch_url_date(url, timeout=per_url_timeout) if fetch_html else (date_from_url(url) or "")
        packed.append(
            {
                "rank": i,
                "title": title,
                "url": url,
                "snippet": "",
                "date": date_norm or "",
            }
        )
        lines.append(f"[{i}] {title}\nURL: {url}\nDATE: {date_norm or '(unknown)'}\n")
    return packed, "\n".join(lines)
