from typing import Dict, Any, List, Tuple
from .prompts import (
    ADAPTIVE_PASSAGE_PROMPT,
    ITERATIVE_CONSOLIDATION_PROMPT,
    FINALIZATION_PROMPT,
)
from .eval import extract_gold, em_match
from .data import extract_external_docs

import re

DOC_TAG_RE = re.compile(r'^\s*\[Doc#I(\d+)\s*\|\s*internal\]', re.MULTILINE)

def adaptive_passage_generation(llm, question: str, mhat: int = 4) -> str:
    prompt = ADAPTIVE_PASSAGE_PROMPT.format(question=question, mhat=mhat)
    out = llm.chat([
        {"role":"system","content":"You generate careful, factual passages and admit uncertainty."},
        {"role":"user","content": prompt}
    ]).strip()

    # LLM이 'NONE'을 반환하면 내부 지식 없음 → 최소 한 개의 빈 내부 문서로 대체
    if out.upper().strip() == "NONE":
        return "[Doc#I1 | internal]\nI don't know."

    # 헤더가 없다면 안전하게 하나의 내부 문서로 감싸기 (프롬프트 미준수 대비)
    if not DOC_TAG_RE.search(out):
        out = f"[Doc#I1 | internal]\n{out}"

    return out

# def adaptive_passage_generation(llm, question: str) -> str:
#     prompt = ADAPTIVE_PASSAGE_PROMPT.format(question=question)
#     out = llm.chat([
#         {"role":"system","content":"You generate careful, factual passages and admit uncertainty."},
#         {"role":"user","content": prompt}
#     ])
#     return f"[Doc#I1 | internal]\n{out.strip()}"

def iterative_consolidation(llm, context_init: str, last_context: str, question: str) -> str:
    prompt = ITERATIVE_CONSOLIDATION_PROMPT.format(
        context_init=context_init, context=last_context, question=question
    )
    out = llm.chat([
        {"role":"system","content":"You consolidate, cluster, and separate conflicting evidence with source tags."},
        {"role":"user","content": prompt}
    ])
    return out.strip()

def finalization(llm, context_init: str, consolidated: str, question: str) -> str:
    prompt = FINALIZATION_PROMPT.format(
        context_init=context_init, context=consolidated, question=question
    )
    out = llm.chat([
        {"role":"system","content":"Provide the final answer. If unknown, say 'I don't know'. Include confidence."},
        {"role":"user","content": prompt}
    ])
    return out.strip()

def run_astute_on_row(row: Dict[str, Any], subset: str, k: int,
                      llm, fetch_urls: bool, summarize_ext: bool,
                      max_rounds: int) -> Dict[str, Any]:
    q = row.get("question", "")
    internal_doc = adaptive_passage_generation(llm, q)
    externals = extract_external_docs(row, subset, k, fetch_urls, llm, q, summarize_ext)
    context_init = internal_doc + ("\n\n" + "\n\n".join(externals) if externals else "")
    last_ctx = context_init
    for _ in range(max_rounds):
        last_ctx = iterative_consolidation(llm, context_init, last_ctx, q)
    answer_text = finalization(llm, context_init, last_ctx, q)
    golds = extract_gold(row)
    return {
        "question": q,
        "answer_pred": answer_text,
        "golds": golds,
        "em": em_match(answer_text, golds),
        "urls": row.get("urls", None),
    }
