from __future__ import annotations
import json
from typing import List, Dict, Any, Optional

try:
    from datasets import load_dataset  # pip install datasets
except Exception:
    load_dataset = None  # type: ignore


def _coerce_str_list(x) -> List[str]:
    if isinstance(x, list):
        return [str(u) for u in x if isinstance(u, (str, bytes))]  # keep only strings
    if isinstance(x, str):
        return [x]
    return []


def _pick(d: Dict[str, Any], *keys: str) -> Dict[str, Any]:
    """Pick a subset of keys, ignoring missing ones."""
    out = {}
    for k in keys:
        if k in d:
            out[k] = d[k]
    return out


def load_sealqa_local(path: str, limit: int = 5) -> List[Dict[str, Any]]:
    """
    Load SealQA-like JSON/JSONL from local file and normalize minimal fields:
    { id, question, urls, answer?, meta? }.
    """
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
        if not text:
            return []
        if "\n" in text and text.lstrip().startswith("{") and not text.strip().startswith("["):
            items = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            obj = json.loads(text)
            items = obj if isinstance(obj, list) else [obj]

    out: List[Dict[str, Any]] = []
    for i, it in enumerate(items):
        q = it.get("question") or it.get("query") or ""
        urls = it.get("urls") or it.get("links") or it.get("evidence_urls") or []
        urls = _coerce_str_list(urls)
        entry = {
            "id": it.get("id") or it.get("_id") or it.get("idx") or i,
            "question": str(q),
            "urls": urls,
            "answer": it.get("answer"),
            "meta": _pick(
                it,
                "freshness",
                "question_types",
                "effective_year",
                "search_results",
                "topic",
                "golds",
            ),
        }
        out.append(entry)
        if len(out) >= limit:
            break
    return out


def load_sealqa_hf(
    dataset_name: str = "vtllms/sealqa",
    config_name: str = "seal_0",   # seal_0 | seal_hard | longseal
    split: str = "test",
    limit: int = 5,
) -> List[Dict[str, Any]]:
    """
    Load vtllms/sealqa from Hugging Face with explicit config (name) and split.
    Normalizes per-row to:
      {
        id: int,
        question: str,
        urls: List[str],
        answer: Optional[str],  # gold answer when provided
        meta: { freshness, question_types, effective_year, search_results, topic, golds }
      }
    """
    if load_dataset is None:
        raise RuntimeError("`datasets` not installed. Run: pip install datasets")

    ds = load_dataset(dataset_name, name=config_name, split=split)
    out: List[Dict[str, Any]] = []
    for i, row in enumerate(ds):
        if i >= limit:
            break
        it = dict(row)

        # Fields per vtllms/sealqa (see dataset viewer)
        q = it.get("question") or ""
        urls = _coerce_str_list(it.get("urls"))
        ans = it.get("answer")

        entry = {
            "id": i,  # dataset doesn't expose a stable id; use index
            "question": str(q),
            "urls": urls,
            "answer": ans,
            "meta": _pick(
                it,
                "freshness",
                "question_types",
                "effective_year",
                "search_results",
                "topic",
                "golds",
            ),
        }
        out.append(entry)
    return out
