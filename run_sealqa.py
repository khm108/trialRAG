#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
import argparse
import json

from dotenv import load_dotenv, find_dotenv

from trial_rag.roles.lawyer import Lawyer
from trial_rag.roles.judge import Judge
from trial_rag.roles.prosecutor import Prosecutor
from trial_rag.clients.llm import LLMClient
from trial_rag.clients.search import GoogleCSE
from trial_rag.datasets.sealqa import load_sealqa_local, load_sealqa_hf
from trial_rag.config import DEFAULT_LLM_MODEL


def build_parser():
    p = argparse.ArgumentParser("Run Trial RAG on vtllms/sealqa (top-N)")
    p.add_argument("--top_n", type=int, default=5)
    p.add_argument("--llm_model", default=DEFAULT_LLM_MODEL)

    # Choose source: HF (default) or local
    p.add_argument("--hf_dataset", default="vtllms/sealqa",
                   help='HF dataset path (default: "vtllms/sealqa")')
    p.add_argument("--hf_config", default="seal_0",
                   help='HF config(name): "seal_0" | "seal_hard" | "longseal"')
    p.add_argument("--hf_split", default="test")
    p.add_argument("--sealqa_path", default=None,
                   help="Optional local JSON/JSONL path (overrides HF if provided)")

    p.add_argument("--no_fetch_html", action="store_true",
                   help="Do not fetch article pages for date/title metadata (faster, less accurate)")
    return p


def main(argv=None):
    # Load environment variables from .env (OPENAI_API_KEY, GOOGLE_CSE_KEY, GOOGLE_CSE_CX)
    load_dotenv(find_dotenv(), override=False)

    args = build_parser().parse_args(argv)

    # Load dataset items
    if args.sealqa_path:
        items = load_sealqa_local(args.sealqa_path, limit=args.top_n)
    else:
        items = load_sealqa_hf(
            dataset_name=args.hf_dataset,
            config_name=args.hf_config,
            split=args.hf_split,
            limit=args.top_n,
        )

    # Build clients and roles
    llm = LLMClient(model=args.llm_model)
    search = GoogleCSE()
    # print("==검색결과==")
    # print(search)

    lawyer = Lawyer(llm)
    pros = Prosecutor(llm, search, fetch_html=not args.no_fetch_html)
    judge = Judge(llm)

    results = []
    for it in items:
        q = it.get("question") or ""
        urls = it.get("urls") or []
        gold = it.get("answer")
        meta = it.get("meta", {})

        law_out = lawyer.run(q)
        pros_out = pros.run_with_urls(q, urls) if urls else pros.run(q)

        law_pkg = {"answer": law_out.answer, "evidences": [e.__dict__ for e in law_out.evidences]}
        pros_pkg = {"answer": pros_out.answer, "evidences": [e.__dict__ for e in pros_out.evidences]}
        judge_answer, judge_query, _raw = judge.run(q, law_pkg, pros_pkg)

        results.append(
            {
                "id": it.get("id"),
                "question": q,
                "gold_answer": gold,        # from dataset (if present)
                "meta": meta,               # freshness, types, etc.
                "lawyer": law_pkg,
                "prosecutor": pros_pkg,
                "judge": {"answer": judge_answer, "query": judge_query},
            }
        )

    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
