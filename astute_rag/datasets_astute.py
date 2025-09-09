# -*- coding: utf-8 -*-
from typing import Dict, Any, List, Tuple
from datasets import load_dataset

def _to_list(x):
    if x is None: return []
    if isinstance(x, list): return [str(v) for v in x]
    return [str(x)]

# def load_nq(limit: int = 5):
#     """
#     Natural Questions (sentence-transformers/natural-questions, subset=pair)
#     실제 컬럼: query, answer
#     """
#     # ds = load_dataset("sentence-transformers/natural-questions", split="train")
#     ds = load_dataset("sentence-transformers/natural-questions",
#                       split=f"train[:{limit}]",
#                       verification_mode="no_checks")

#     ds = ds.select(range(min(limit, len(ds))))
#     rows = []
#     for r in ds:
#         q = r.get("question") or r.get("query") or r.get("text")
#         a = r.get("answer")
#         if not q:
#             # 방어적으로 필드 이름을 출력해 디버깅
#             q = str(next(iter(r.values())))  # 최후의 보루 (비권장)
#         rows.append({
#             "id": r.get("id", None),
#             "question": str(q),
#             "answers": [str(a)] if a is not None else [],
#             "meta": {"source": "nq"},
#         })
#     return rows

def load_nq_simplified(limit: int = 5, split: str = "test"):
    """
    HF: LLukas22/nq-simplified
    fields: question (str), answers (dict with 'text': List[str], 'answer_start': List[int])
    """
    ds = load_dataset("LLukas22/nq-simplified",
                      split=f"{split}[:{limit}]",
                      verification_mode="no_checks")
    rows = []
    for r in ds:
        ans_dict = r.get("answers") or {}
        golds = ans_dict.get("text") or []
        rows.append({
            "id": r.get("id", None),
            "question": r["question"],
            "answers": [str(a) for a in golds],
            "meta": {"source": "nq-simplified", "split": split},
        })
    return rows

def load_triviaqa(limit: int = 5):
    """
    TriviaQA
    HF 예시: mandarjoshi/trivia_qa, subset=rc
    answer는 dict 형식(answer.value / answer.aliases)
    """
    # ds = load_dataset("mandarjoshi/trivia_qa", "rc", split="validation")
    ds = load_dataset("mandarjoshi/trivia_qa", "rc",
                      split=f"validation[:{limit}]",
                      verification_mode="no_checks")
    
    ds = ds.select(range(min(limit, len(ds))))
    rows = []
    for r in ds:
        ans = []
        if isinstance(r.get("answer"), dict):
            v = r["answer"].get("value")
            als = r["answer"].get("aliases", [])
            ans = _to_list(v) + _to_list(als)
        else:
            ans = _to_list(r.get("answer"))
        rows.append({
            "id": r.get("question_id", None),
            "question": r["question"],
            "answers": list({a.strip() for a in ans if a}),
            "meta": {"source": "triviaqa"},
        })
    return rows

def load_bioasq(limit: int = 5):
    """
    BioASQ (MRQA 포맷이 단순)
    HF 예시: lucadiliello/bioasqqa
    필드: question, answers (list[str])
    """
    # ds = load_dataset("lucadiliello/bioasqqa", split="validation")
    ds = load_dataset("lucadiliello/bioasqqa",
                      split=f"test[:{limit}]",
                      verification_mode="no_checks")
    
    ds = ds.select(range(min(limit, len(ds))))
    rows = []
    for r in ds:
        rows.append({
            "id": r.get("qid", None) or r.get("id", None),
            "question": r["question"],
            "answers": _to_list(r.get("answers")),
            "meta": {"source": "bioasq"},
        })
    return rows

def load_popqa(limit: int = 5):
    # ds = load_dataset("akariasai/PopQA", split="train").select(range(limit))
    ds = load_dataset("akariasai/PopQA",
                      split=f"test[:{limit}]",
                      verification_mode="no_checks")

    rows = []
    for r in ds:
        answers = []
        if "possible_answers" in r and r["possible_answers"]:
            answers += [str(a) for a in r["possible_answers"]]
        # (호환용) 다른 변형에서만 보일 수 있는 필드
        if "answer" in r and r["answer"]:
            answers.append(str(r["answer"]))
        if "object_entity" in r and r["object_entity"]:
            answers.append(str(r["object_entity"]))
        rows.append({
            "id": r.get("id"),
            "question": r["question"],
            "answers": sorted({a.strip() for a in answers if a}),
            "meta": {"source": "popqa"},
        })
    return rows

# def load_all_four(per_dataset: int = 5) -> List[Tuple[str, Dict[str, Any]]]:
#     """[(dataset_name, sample_dict), ...] 형태로 합침."""
#     out = []
#     for name, loader in [
#         ("nq", load_nq),
#         ("triviaqa", load_triviaqa),
#         ("bioasq", load_bioasq),
#         ("popqa", load_popqa),
#     ]:
#         for row in loader(per_dataset):
#             out.append((name, row))
#     return out

def load_all_four(per_dataset: int = 5) -> List[Tuple[str, Dict[str, Any]]]:
    """
    nq_variant: 'simplified' -> LLukas22/nq-simplified (test split)
                'st'         -> sentence-transformers/natural-questions (기존)
    """
    out = []
    # NQ 선택
    
    for row in load_nq_simplified(per_dataset, split="test"):
        out.append(("nq", row))
    

    for name, loader in [
        ("triviaqa", load_triviaqa),
        ("bioasq", load_bioasq),
        ("popqa", load_popqa),
    ]:
        for row in loader(per_dataset):
            out.append((name, row))
    return out