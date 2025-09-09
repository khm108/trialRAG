from __future__ import annotations
import re, json
from typing import Optional, Any, List
from datetime import datetime
from zoneinfo import ZoneInfo
from dateutil import parser as dateparser
from bs4 import BeautifulSoup


SEOUL_TZ = ZoneInfo("Asia/Seoul")


URL_DATE_PATTERNS = [
    re.compile(r"/(20\d{2})/(0[1-9]|1[0-2])/(0[1-9]|[12]\d|3[01])/"), # /YYYY/MM/DD/
    re.compile(r"/(20\d{2})-(0[1-9]|1[0-2])-(0[1-9]|[12]\d|3[01])/"), # /YYYY-MM-DD/
]


DATE_META_KEYS = [
    # OpenGraph / Article
    "article:published_time", "article:modified_time", "og:updated_time",
    # Schema.org
    "datePublished", "dateModified", "pubdate", "article:created_time",
    # Common fallbacks
    "publish_date", "date", "dc.date", "dcterms.created", "dcterms.modified",
]


def norm_date(s: str | None) -> Optional[str]:
    if not s:
        return None
    try:
        dt = dateparser.parse(s)
        if not dt:
            return None
        if dt.tzinfo is not None:
            try:
                dt = dt.astimezone(SEOUL_TZ)
            except Exception:
                pass
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return None


def date_from_url(url: str) -> Optional[str]:
    for pat in URL_DATE_PATTERNS:
        m = pat.search(url)
        if m:
            try:
                y, mth, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
                return f"{y:04d}-{mth:02d}-{d:02d}"
            except Exception:
                continue
    return None


def extract_best_date_from_html(html: str) -> Optional[str]:
    try:
        soup = BeautifulSoup(html, "html.parser")
        # 1) Meta tags
        metas = soup.find_all("meta")
        for m in metas:
            k = (m.get("property") or m.get("name") or "").strip().lower()
            v = (m.get("content") or "").strip()
            if not k or not v:
                continue
            for target in DATE_META_KEYS:
                if k == target.lower():
                    nd = norm_date(v)
                    if nd:
                        return nd

        # 2) <time datetime="...">
        for t in soup.find_all("time"):
            dt_attr = (t.get("datetime") or "").strip()
            if dt_attr:
                nd = norm_date(dt_attr)
                if nd:
                    return nd
        
        # 3) JSON-LD
        for script in soup.find_all("script", type="application/ld+json"):
            try:
                j = json.loads(script.text)
                if isinstance(j, dict):
                    for k in ["datePublished", "dateModified", "uploadDate", "dateCreated"]:
                        nd = norm_date(j.get(k))
                        if nd:
                            return nd
                elif isinstance(j, list):
                    for item in j:
                        if isinstance(item, dict):
                            for k in ["datePublished", "dateModified", "uploadDate", "dateCreated"]:
                                nd = norm_date(item.get(k))
                                if nd:
                                    return nd
            except Exception:
                continue
    except Exception:
        return None
    return None