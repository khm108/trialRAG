#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
환경 변수(.env) 로딩 & OpenAI 키 점검 디버거

- .env 탐색/로드 경로, CWD, sys.path, 파이썬 인터프리터 버전 출력
- .env 로딩 전/후 OPENAI_API_KEY 존재 여부 확인
- 키가 있으면 마스킹해서 일부만 출력
"""

import os, sys, platform
from pathlib import Path

def mask(s: str, head: int = 4, tail: int = 4) -> str:
    if not s: return ""
    if len(s) <= head + tail: return s[0] + "***"
    return f"{s[:head]}...{s[-tail:]} (len={len(s)})"

def print_header(title: str):
    print("\n" + "="*10 + f" {title} " + "="*10)

def main():
    print_header("Python / CWD / sys.path")
    print("PYTHON      :", sys.executable)
    print("VERSION     :", sys.version.split()[0], platform.platform())
    print("CWD         :", Path().resolve())
    print("sys.path[0] :", sys.path[0])

    # ── .env 로드 전 상태 점검 ────────────────────────────────
    print_header("Before load_dotenv")
    before = os.getenv("OPENAI_API_KEY")
    print("OPENAI_API_KEY exists? ->", bool(before))
    if before:
        print("OPENAI_API_KEY (masked):", mask(before))

    # ── .env 탐색 및 로드 ────────────────────────────────────
    print_header(".env search & load")
    try:
        from dotenv import load_dotenv, find_dotenv
    except Exception as e:
        print("python-dotenv 미설치. 설치하세요: pip install python-dotenv")
        raise

    # (1) 프로젝트 루트 추정: scripts/ 상위 폴더
    THIS = Path(__file__).resolve()
    ROOT = THIS.parents[1]   # <repo_root>/scripts/debug_env.py 기준
    candidates = [
        ROOT / ".env",
        Path().resolve() / ".env",   # 현재 CWD
        Path.home() / ".env",
        Path(find_dotenv(usecwd=True))  # 파이썬-도트엔브 기본 탐색
    ]
    # 고유한(존재하는) 후보만
    uniq = []
    seen = set()
    for p in candidates:
        try:
            p = Path(p)
            if p.exists() and str(p) not in seen:
                uniq.append(p)
                seen.add(str(p))
        except Exception:
            pass

    if not uniq:
        print("찾은 .env 없음. 루트/현재폴더에 .env가 있는지 확인하세요.")
    else:
        for i, p in enumerate(uniq, 1):
            print(f"[{i}] found: {p}")

        # 가장 첫번째 후보를 로드 (필요시 override=True로 강제 덮어쓰기)
        env_path = uniq[0]
        ok = load_dotenv(env_path, override=True)
        print("load_dotenv(...) ->", ok, " | loaded_path:", env_path)

    # ── .env 로드 후 상태 점검 ────────────────────────────────
    print_header("After load_dotenv")
    after = os.getenv("OPENAI_API_KEY")
    print("OPENAI_API_KEY exists? ->", bool(after))
    if after:
        print("OPENAI_API_KEY (masked):", mask(after))

    # ── OpenAI 클라이언트 초기화 테스트(네트워크 호출 X) ─────
    if os.getenv("OPENAI_API_KEY"):
        try:
            from openai import OpenAI
            client = OpenAI()  # 환경변수 자동 사용
            print("OpenAI client init: OK")
            print("모델 호출은 비용이 들 수 있어 생략합니다. (원하면 아래 주석 해제)")
            # resp = client.chat.completions.create(
            #     model="gpt-4o-mini",
            #     messages=[{"role":"user","content":"ping"}],
            #     max_tokens=1
            # )
            # print("Test call OK:", bool(resp))
        except Exception as e:
            print("OpenAI client init FAILED:", repr(e))
    else:
        print("OPENAI_API_KEY가 여전히 없음. .env 위치/포맷 확인 필요.")

    # ── 추가로 검색 키들도 확인(있으면 True) ────────────────
    print_header("Other keys")
    print("GOOGLE_CSE_KEY:", bool(os.getenv("GOOGLE_CSE_KEY")))
    print("GOOGLE_CSE_CX :", bool(os.getenv("GOOGLE_CSE_CX")))
    print("BRAVE_SEARCH_KEY:", bool(os.getenv("BRAVE_SEARCH_KEY")))
    print("SERPAPI_KEY:", bool(os.getenv("SERPAPI_KEY")))

if __name__ == "__main__":
    main()
