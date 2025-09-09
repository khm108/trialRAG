import re
from typing import Any, Dict, List
from .utils import normalize_text

def extract_gold(row: Dict[str, Any]) -> List[str]:
    if "golds" in row and row["golds"]:
        if isinstance(row["golds"], list):
            return [str(x) for x in row["golds"]]
    if "answer" in row and row["answer"]:
        if isinstance(row["answer"], list):
            return [str(x) for x in row["answer"]]
        return [str(row["answer"])]
    return []

def em_match(pred: str, golds: List[str]) -> bool:
    p = normalize_text(pred)
    m = re.search(r"(?i)answer\s*:\s*(.+)", pred)
    if m:
        p = normalize_text(m.group(1))
    for g in golds:
        if normalize_text(g) in p or p in normalize_text(g):
            return True
    return False
