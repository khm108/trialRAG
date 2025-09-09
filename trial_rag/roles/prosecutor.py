from __future__ import annotations
import json
from typing import List

from ..schema import Evidence, RoleOutput
from ..prompts import PROSECUTOR_SYS, PROSECUTOR_USER_TMPL
from ..clients.search import GoogleCSE, pack_cse_results, pack_urls_as_results


class Prosecutor:
    def __init__(self, llm_client, search_client: GoogleCSE, fetch_html: bool = True, per_url_timeout: int = 8):
        self.llm = llm_client
        self.search = search_client
        self.fetch_html = fetch_html
        self.per_url_timeout = per_url_timeout

    def run(self, question: str, web_top_k: int = 6) -> RoleOutput:
        """Default path: use Google CSE to find sources."""
        items = self.search.search(question, num=web_top_k)
        packed, results_block = pack_cse_results(
            items, max_fetch=web_top_k, fetch_html=self.fetch_html, per_url_timeout=self.per_url_timeout
        )
        print("==검색결과==")  # DEBUG
        print(json.dumps({"cse_items_raw": items, "prosecutor_packed": packed}, ensure_ascii=False, indent=2))
        
        user = PROSECUTOR_USER_TMPL.format(q=question, results=results_block)
        raw = self.llm.chat(PROSECUTOR_SYS, user, json_mode=True)
        try:
            data = json.loads(raw)
            evs: List[Evidence] = []
            for e in data.get("evidences", []):
                sent = (e.get("sentence") or "").strip()
                date = (e.get("date") or "").strip()
                url = (e.get("url") or "").strip()
                title = (e.get("source_title") or "").strip()
                if sent:
                    evs.append(
                        Evidence(
                            sentence=sent,
                            date=date,
                            url=url,
                            source_title=title,
                            source="external",
                        )
                    )
            return RoleOutput(answer=(data.get("answer") or "").strip(), evidences=evs, raw=data)
        except Exception:
            return RoleOutput(answer="", evidences=[], raw={"parse_error": raw, "search": packed})

    def run_with_urls(self, question: str, urls: List[str]) -> RoleOutput:
        """
        Use a given list of URLs (e.g., from SealQA) instead of running a web search.
        Dates are extracted from page metadata; titles fetched from <title>.
        """
        packed, results_block = pack_urls_as_results(
            urls, fetch_html=self.fetch_html, per_url_timeout=self.per_url_timeout
        )
        user = PROSECUTOR_USER_TMPL.format(q=question, results=results_block)
        print(json.dumps({"prosecutor_packed": packed}, ensure_ascii=False, indent=2), flush=True)
        raw = self.llm.chat(PROSECUTOR_SYS, user, json_mode=True)
        try:
            data = json.loads(raw)
            evs: List[Evidence] = []
            for e in data.get("evidences", []):
                sent = (e.get("sentence") or "").strip()
                date = (e.get("date") or "").strip()
                url = (e.get("url") or "").strip()
                title = (e.get("source_title") or "").strip()
                if sent:
                    evs.append(
                        Evidence(
                            sentence=sent,
                            date=date,
                            url=url,
                            source_title=title,
                            source="external",
                        )
                    )
            return RoleOutput(answer=(data.get("answer") or "").strip(), evidences=evs, raw=data)
        except Exception:
            return RoleOutput(answer="", evidences=[], raw={"parse_error": raw, "urls": urls})
