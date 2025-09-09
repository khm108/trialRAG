#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
materialize_pool.py  (TOP-N → single JSON)
- 각 데이터셋에서 '앞에서부터' N개를 가져와 Google CSE로 검색
- 결과를 단일 JSON 파일(리스트)로 저장
- 이후 run_astute_baseline.py에서 --pool_path 로 불러-only 실행
"""
from __future__ import annotations
import os, sys, json
from pathlib import Path
from typing import Dict, Any, List
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env", override=True)

from datasets import load_dataset
from astute_rag.searcher import search_and_fetch_google

# ───────── 상위 N 로더들 ─────────
def top_n_nq_simplified(n: int, split: str = "test"):
    ds = load_dataset("LLukas22/nq-simplified",
                      split=f"{split}[:{n}]",
                      verification_mode="no_checks")
    rows = []
    for r in ds:
        golds = (r.get("answers") or {}).get("text") or []
        rows.append({"id": r.get("id"), "question": r["question"], "answers": [str(a) for a in golds]})
    return rows

def top_n_triviaqa(n: int):
    ds = load_dataset("mandarjoshi/trivia_qa", "rc",
                      split=f"validation[:{n}]",
                      verification_mode="no_checks")
    rows = []
    for r in ds:
        ans = []
        if isinstance(r.get("answer"), dict):
            v = r["answer"].get("value"); als = r["answer"].get("aliases", [])
            if v: ans.append(v)
            if als: ans += als
        elif r.get("answer"):
            ans.append(r["answer"])
        rows.append({"id": r.get("question_id"), "question": r["question"], "answers": list({str(a) for a in ans if a})})
    return rows

def top_n_bioasq(n: int):
    ds = load_dataset("lucadiliello/bioasqqa",
                      split=f"test[:{n}]",
                      verification_mode="no_checks")
    return [{"id": r.get("qid") or r.get("id"), "question": r["question"], "answers": [str(x) for x in (r.get("answers") or [])]} for r in ds]

def top_n_popqa(n: int):
    ds = load_dataset("akariasai/PopQA",
                      split=f"train[:{n}]",
                      verification_mode="no_checks")
    rows = []
    for r in ds:
        answers = []
        if r.get("possible_answers"): answers += [str(a) for a in r["possible_answers"]]
        if r.get("answer"): answers.append(str(r["answer"]))
        if r.get("object_entity"): answers.append(str(r["object_entity"]))
        rows.append({"id": r.get("id"), "question": r["question"], "answers": sorted({a.strip() for a in answers if a})})
    return rows

SAMPLERS = {
    "nq": top_n_nq_simplified,
    "triviaqa": top_n_triviaqa,
    "bioasq": top_n_bioasq,
    "popqa": top_n_popqa,
}

def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_dataset", type=int, default=1000, help="각 데이터셋에서 앞의 N개 사용")
    ap.add_argument("--k", type=int, default=6, help="검색 결과 개수")
    ap.add_argument("--datasets", type=str, default="nq,triviaqa,bioasq,popqa")
    ap.add_argument("--out", type=str, default="cache/pool_4datasets_top.json")
    args = ap.parse_args()

    if not os.getenv("GOOGLE_CSE_KEY") or not os.getenv("GOOGLE_CSE_CX"):
        raise RuntimeError("GOOGLE_CSE_KEY / GOOGLE_CSE_CX 가 .env에 없습니다.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    targets = [x.strip() for x in args.datasets.split(",") if x.strip()]
    all_records: List[Dict[str, Any]] = []

    for ds_name in targets:
        if ds_name not in SAMPLERS:
            print(f"skip unknown dataset: {ds_name}")
            continue
        print(f"\n=== {ds_name} | topN={args.per_dataset} | k={args.k} ===")
        rows = SAMPLERS[ds_name](args.per_dataset)
        total, done = len(rows), 0
        for i, row in enumerate(rows, 1):
            q = row["question"]
            try:
                results = search_and_fetch_google(llm=None, question=q, k=args.k, summarize=False)
                rec = {
                    "dataset": ds_name,
                    "id": row.get("id"),
                    "question": q,
                    "answers": row.get("answers", []),
                    "search_params": {"k": args.k, "provider": "google_cse"},
                    "search": results,
                }
                all_records.append(rec)
                done += 1
                if i % 20 == 0:
                    print(f"  [{i}/{total}] saved={done}")
            except Exception as e:
                print(f"  [{i}/{total}] search failed: {e!r}")
                continue
        print(f"==> {ds_name}: saved {done}/{total}")

    # 단일 JSON 파일로 저장 (리스트)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(all_records, f, ensure_ascii=False)  # 용량 아끼려면 indent 생략
    print(f"\n✔ Pool materialized to {out_path}  (records={len(all_records)})")

if __name__ == "__main__":
    main()
