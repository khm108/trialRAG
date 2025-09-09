from __future__ import annotations
import json
from typing import List
from ..schema import Evidence, RoleOutput
from ..prompts import LAWYER_SYS, LAWYER_USER_TMPL
from ..config import today_kst


class Lawyer:
    def __init__(self, llm_client, fallback_date: str | None = None):
        self.llm = llm_client
        self.fallback_date = fallback_date or today_kst()


    def run(self, question: str) -> RoleOutput:
        user = LAWYER_USER_TMPL.format(q=question, fallback_date=self.fallback_date)
        raw = self.llm.chat(LAWYER_SYS, user, json_mode=True)
        try:
            data = json.loads(raw)
            evs: List[Evidence] = []
            for e in data.get("evidences", []):
                sent = (e.get("sentence") or "").strip()
                date = (e.get("date") or self.fallback_date).strip()
                if sent:
                    evs.append(Evidence(sentence=sent, date=date, source="internal"))
            return RoleOutput(answer=(data.get("answer") or "").strip(), evidences=evs, raw=data)
        except Exception:
            return RoleOutput(answer="", evidences=[], raw={"parse_error": raw})