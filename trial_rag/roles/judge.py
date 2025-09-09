from __future__ import annotations
import json, re
from typing import Optional
from ..prompts import JUDGE_SYS, JUDGE_USER_TMPL


ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
QUERY_RE = re.compile(r"<query>(.*?)</query>", re.DOTALL)


class Judge:
    def __init__(self, llm_client):
        self.llm = llm_client


    def run(self, question: str, lawyer_pkg: dict, prosecutor_pkg: dict) -> tuple[str, Optional[str], str]:
        user = JUDGE_USER_TMPL.format(q=question, lawyer_json=json.dumps(lawyer_pkg, ensure_ascii=False, indent=2), pros_json=json.dumps(prosecutor_pkg, ensure_ascii=False, indent=2))
        raw = self.llm.chat(JUDGE_SYS, user, json_mode=False, max_tokens=800)
        ans = None
        qry = None
        m = ANSWER_RE.search(raw)
        if m:
            ans = m.group(1).strip()
        mq = QUERY_RE.search(raw)
        if mq:
            qry = mq.group(1).strip()
        return ans or "", qry, raw