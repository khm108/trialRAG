#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Astute RAG baseline on 4 datasets (NQ, TriviaQA, BioASQ, PopQA)
- 각 데이터셋 상위 N개만 수행 (--per_dataset)
- Google CSE만 사용 (중간 로그: 질의, 검색결과, 요약, 답안 출력)
"""
import argparse, json, os, re, sys
from pathlib import Path
from dotenv import load_dotenv

# ── repo 루트 및 .env 로드 ───────────────────────────────────
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from astute_rag.llm import LLM
from astute_rag.prompts import ADAPTIVE_PASSAGE_PROMPT, ITERATIVE_CONSOLIDATION_PROMPT, FINALIZATION_PROMPT
from astute_rag.datasets_astute import load_all_four
from astute_rag.searcher import search_and_fetch_google, results_to_prompt_docs

# ── 유틸 ─────────────────────────────────────────────────────
DOC_TAG_RE = re.compile(r'^\s*\[Doc#([^\]|]+)\s*\|\s*([^\]]+)\]', re.MULTILINE)

def count_docs(text: str) -> int:
    """[Doc#X | source] 형태의 문서 태그 개수 세기"""
    if not text:
        return 0
    return len(DOC_TAG_RE.findall(text))

def list_doc_tags(text: str, max_len: int = 120) -> str:
    """간단 요약용 태그 나열 (예: I1|internal, 1|external, ...)"""
    if not text:
        return ""
    tags = [f"{i}|{s}".strip() for (i, s) in DOC_TAG_RE.findall(text)]
    joined = ", ".join(tags)
    return (joined[:max_len] + "…") if len(joined) > max_len else joined

def _norm(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s]", "", s)
    return s

def _em(pred: str, golds):
    p = _norm(pred)
    m = re.search(r"(?i)answer\s*:\s*(.+)", pred)
    if m: p = _norm(m.group(1))
    for g in golds:
        if _norm(str(g)) in p or p in _norm(str(g)):
            return True
    return False

def _chat(llm: LLM, system: str, user: str) -> str:
    return llm.chat([{"role":"system","content": system},
                     {"role":"user","content": user}])

# def _adaptive(llm, q: str) -> str:
#     user = ADAPTIVE_PASSAGE_PROMPT.format(question=q)
#     out = _chat(llm, "You generate careful, factual passages and admit uncertainty.", user)
#     return f"[Doc#I1 | internal]\n{out.strip()}"

# 개수 동적으로 생성하도록 수정한거
def _adaptive(llm, q: str, mhat: int) -> str:
    user = ADAPTIVE_PASSAGE_PROMPT.format(question=q, mhat=mhat)
    return llm.chat(
        [{"role":"system","content":"You generate careful, factual passages and admit uncertainty."},
         {"role":"user","content": user}]
    ).strip()

def _iter_cons(llm, context_init: str, last_context: str, q: str) -> str:
    user = ITERATIVE_CONSOLIDATION_PROMPT.format(context_init=context_init, context=last_context, question=q)
    return _chat(llm, "You consolidate, cluster, and separate conflicting evidence with source tags.", user).strip()

def _finalize(llm, context_init: str, consolidated: str, q: str) -> str:
    user = FINALIZATION_PROMPT.format(context_init=context_init, context=consolidated, question=q)
    return _chat(llm, "Provide the final answer. If unknown, say 'I don't know'. Include confidence.", user).strip()

def boolean(v: str) -> bool:
    return str(v).lower() in {"1","true","yes","y","t"}

def print_header(title: str):
    print("\n" + "="*10 + f" {title} " + "="*10)

def print_search_block(question: str, results, max_snip: int = 240):
    print_header("Google Search")
    print("Query:", question)
    if not results:
        print("No results.")
        return
    for r in results:
        print(f"[{r['rank']}] {r['title']}")
        print(f"    URL     : {r['url']}")
        if r.get("snippet"):
            s = (r['snippet'][:max_snip] + "…") if len(r['snippet']) > max_snip else r['snippet']
            print(f"    Snippet : {s}")
        if r.get("summary"):
            s2 = (r['summary'][:max_snip] + "…") if len(r['summary']) > max_snip else r['summary']
            print(f"    Summary : {s2}")

# ── 메인 ─────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_dataset", type=int, default=5)
    ap.add_argument("--k", type=int, default=6, help="검색 결과 문서 수")
    ap.add_argument("--max_rounds", type=int, default=2)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max_tokens", type=int, default=1024)
    ap.add_argument("--model", type=str, default="gpt-4o-mini")
    ap.add_argument("--provider", type=str, default="openai", choices=["openai","transformers"])
    ap.add_argument("--summarize_ext", type=str, default="true")
    ap.add_argument("--verbose", type=str, default="true", help="중간 로그 출력 여부")
    ap.add_argument("--save_path", type=str, default="astute_baseline_4datasets_google.json")
    ap.add_argument("--internal_mhat", type=int, default=2)
    args = ap.parse_args()

    # 키 확인 (없으면 즉시 에러)
    if not os.getenv("OPENAI_API_KEY") and args.provider == "openai":
        raise RuntimeError("OPENAI_API_KEY가 없습니다. .env에 넣거나 export 해주세요.")
    if not os.getenv("GOOGLE_CSE_KEY") or not os.getenv("GOOGLE_CSE_CX"):
        raise RuntimeError("GOOGLE_CSE_KEY / GOOGLE_CSE_CX가 없습니다. .env에 넣어주세요.")

    llm = LLM(args.provider, args.model, args.temperature, args.max_tokens)
    pool = load_all_four(args.per_dataset)
    results, tally = [], {"nq":0,"triviaqa":0,"bioasq":0,"popqa":0}
    cnt, correct = 0, 0
    verbose = boolean(args.verbose)
    do_summ = boolean(args.summarize_ext)

    for ds_name, row in pool:
        q = row["question"]; golds = row["answers"]

        print_header(f"{ds_name.upper()}  (#{cnt+1})")
        print("Question:", q)

        # 1) internal passage
        internal = _adaptive(llm, q, mhat=args.internal_mhat)
        if verbose:
            print_header("Internal Doc")
            print(internal[:600] + ("…" if len(internal) > 600 else ""))

        # 2) Google Search + fetch + summarize
        g_results = search_and_fetch_google(llm, q, k=args.k, summarize=do_summ)
        if verbose:
            print_search_block(q, g_results)

        # prompt docs
        exts_docs = results_to_prompt_docs(g_results)
        context_init = internal + ("\n\n" + "\n\n".join(exts_docs) if exts_docs else "")

        # Consolidation 루프
        
        # last = context_init
        # for _ in range(args.max_rounds):
        #     last = _iter_cons(llm, context_init, last, q)

        if verbose:
            print_header("Consolidation Rounds")
            print(f"Round 0 (pre)  docs={count_docs(context_init)}  tags=[{list_doc_tags(context_init)}]")

        last = context_init
        for r in range(1, args.max_rounds + 1):
            before_n = count_docs(last)
            new_ctx = _iter_cons(llm, context_init, last, q)
            after_n = count_docs(new_ctx)

            if verbose:
                delta = after_n - before_n
                print(f"Round {r}       docs {before_n} -> {after_n} (Δ {delta:+d})")
                print(f"  before tags: [{list_doc_tags(last)}]")
                print(f"  after  tags: [{list_doc_tags(new_ctx)}]")

            last = new_ctx

        # 4) finalization
        pred = _finalize(llm, context_init, last, q)

        em = _em(pred, golds)
        results.append({
            "dataset": ds_name,
            "id": row.get("id"),
            "question": q,
            "answers_gold": golds,
            "answer_pred": pred,
            "em": bool(em),
            "search": [{"rank":r["rank"], "title":r["title"], "url":r["url"], "snippet":r["snippet"]} for r in g_results],
        })
        tally[ds_name] += int(em)
        correct += int(em); cnt += 1

        # 중간 요약 출력
        print_header("Final Answer")
        print(pred)
        print_header("Gold Answers")
        print(golds)
        print(f"EM: {int(em)}   running_acc={correct/cnt:.3f}")

    # 집계 및 저장
    by_ds = {}
    for ds in ["nq","triviaqa","bioasq","popqa"]:
        n = sum(1 for name,_ in pool if name==ds)
        by_ds[ds] = (tally[ds] / max(1,n))

    out = {"per_dataset": args.per_dataset,
           "overall_acc_em": correct / max(1,cnt),
           "by_dataset": by_ds,
           "results": results}
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print_header("Summary")
    print(json.dumps({"overall_acc_em": out["overall_acc_em"], "by_dataset": by_ds}, indent=2, ensure_ascii=False))
    print(f"Saved to {args.save_path}")

if __name__ == "__main__":
    main()
