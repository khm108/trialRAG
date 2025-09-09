from __future__ import annotations
import argparse, json, sys
from trial_rag.pipeline import TrialRAGPipeline
from trial_rag.config import DEFAULT_LLM_MODEL, DEFAULT_WEB_TOP_K
from dotenv import load_dotenv, find_dotenv

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser("Trial RAG — Judge/Lawyer/Prosecutor")
    p.add_argument("--question", required=True, help="User question")
    p.add_argument("--llm_model", default=DEFAULT_LLM_MODEL)
    p.add_argument("--web_top_k", type=int, default=DEFAULT_WEB_TOP_K)
    p.add_argument("--no_fetch_html", action="store_true", help="Do not fetch article pages for date metadata (CSE metadata only)")
    return p


def main(argv=None):
    load_dotenv(find_dotenv(), override=False)
    args = build_parser().parse_args(argv)
    pipe = TrialRAGPipeline(llm_model=args.llm_model, fetch_html=not args.no_fetch_html)
    result = pipe.run(args.question, web_top_k=args.web_top_k)

    # Pretty JSON summary
    print(json.dumps({
        "question": result.question,
        "lawyer": {
            "answer": result.lawyer.answer,
            "evidences": [e.__dict__ for e in result.lawyer.evidences],
        },
        "prosecutor": {
            "answer": result.prosecutor.answer,
            "evidences": [e.__dict__ for e in result.prosecutor.evidences],
        },
        "judge": {
            "answer": result.judge_answer,
            "query": result.judge_query,
        },
    }, ensure_ascii=False, indent=2))


    # Tokenized final outputs (easy to scrape)
    print("\n================= JUDGE OUTPUT =================")
    print(f"<answer>{result.judge_answer}</answer>")
    if result.judge_query:
        print(f"<query>{result.judge_query}</query>")


if __name__ == "__main__":
    main()