#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse, json
from astute_rag.llm import LLM
from astute_rag.data import load_sealqa
from astute_rag.pipeline import run_astute_on_row
from dotenv import load_dotenv
load_dotenv()

def boolean(v: str) -> bool:
    return str(v).lower() in {"1","true","yes","y","t"}

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subset", type=str, default="seal_0", choices=["seal_0","seal_hard","longseal"])
    p.add_argument("--limit", type=int, default=50)
    p.add_argument("--k", type=int, default=8)
    p.add_argument("--fetch_urls", type=boolean, default=False)
    p.add_argument("--summarize_ext", type=boolean, default=True)
    p.add_argument("--max_rounds", type=int, default=2)
    p.add_argument("--provider", type=str, default="openai", choices=["openai","transformers"])
    p.add_argument("--model", type=str, default="gpt-4o-mini")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max_tokens", type=int, default=1024)
    p.add_argument("--save_path", type=str, default="astute_rag_sealqa_results.json")
    args = p.parse_args()

    ds = load_sealqa(args.subset, args.limit)
    llm = LLM(args.provider, args.model, args.temperature, args.max_tokens)

    results, correct = [], 0
    for i, row in enumerate(ds):
        out = run_astute_on_row(
            row=row,
            subset=args.subset,
            k=args.k,
            llm=llm,
            fetch_urls=args.fetch_urls,
            summarize_ext=args.summarize_ext,
            max_rounds=args.max_rounds,
        )
        correct += int(out["em"])
        results.append(out)
        if (i+1) % 5 == 0:
            print(f"[{i+1}/{len(ds)}] EM so far: {correct}/{i+1} = {correct/(i+1):.3f}")

    acc = correct / max(1, len(results))
    print(f"\nFinal EM on {len(results)} samples: {acc:.3f}")
    with open(args.save_path, "w", encoding="utf-8") as f:
        json.dump({"subset": args.subset, "accuracy_em": acc, "results": results}, f, ensure_ascii=False, indent=2)
    print(f"Saved to {args.save_path}")

if __name__ == "__main__":
    main()
