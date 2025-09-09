from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any


@dataclass
class Evidence:
    sentence: str
    date: str # yyyy-mm-dd
    url: Optional[str] = None
    source_title: Optional[str] = None
    source: str = "internal" # "internal" | "external"


@dataclass
class RoleOutput:
    answer: str
    evidences: List[Evidence]
    raw: Optional[Dict[str, Any]] = None # optional raw JSON from the model


@dataclass
class TrialRAGResult:
    question: str
    lawyer: RoleOutput
    prosecutor: RoleOutput
    judge_answer: str
    judge_query: Optional[str]