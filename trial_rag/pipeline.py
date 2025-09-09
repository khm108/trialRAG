from __future__ import annotations
import json
from typing import Optional
from .schema import TrialRAGResult, RoleOutput, Evidence
from .clients.llm import LLMClient
from .clients.search import GoogleCSE
from .roles.lawyer import Lawyer
from .roles.prosecutor import Prosecutor
from .roles.judge import Judge
from .config import DEFAULT_LLM_MODEL, DEFAULT_LLM_TEMPERATURE, DEFAULT_WEB_TOP_K


class TrialRAGPipeline:
    def __init__(self, llm_model: str = DEFAULT_LLM_MODEL, temperature: float = DEFAULT_LLM_TEMPERATURE, fetch_html: bool = True):
        self.llm = LLMClient(model=llm_model, temperature=temperature)
        self.search = GoogleCSE()
        self.lawyer = Lawyer(self.llm)
        self.prosecutor = Prosecutor(self.llm, self.search, fetch_html=fetch_html)
        self.judge = Judge(self.llm)


    def run(self, question: str, web_top_k: int = DEFAULT_WEB_TOP_K) -> TrialRAGResult:
        lawyer_out: RoleOutput = self.lawyer.run(question)
        pros_out: RoleOutput = self.prosecutor.run(question, web_top_k=web_top_k)


        # Prepare compact JSON packages for the Judge
        lawyer_pkg = {
            "answer": lawyer_out.answer,
            "evidences": [e.__dict__ for e in lawyer_out.evidences],
        }
        pros_pkg = {
            "answer": pros_out.answer,
            "evidences": [e.__dict__ for e in pros_out.evidences],
        }


        judge_answer, judge_query, judge_raw = self.judge.run(question, lawyer_pkg, pros_pkg)

        return TrialRAGResult(
            question=question,
            lawyer=lawyer_out,
            prosecutor=pros_out,
            judge_answer=judge_answer,
            judge_query=judge_query,
        )