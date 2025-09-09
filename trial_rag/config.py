from __future__ import annotations
from datetime import datetime
from zoneinfo import ZoneInfo


SEOUL_TZ = ZoneInfo("Asia/Seoul")


def today_kst() -> str:
    return datetime.now(SEOUL_TZ).strftime("%Y-%m-%d")

# Defaults
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_TEMPERATURE = 0.2
DEFAULT_WEB_TOP_K = 6


# Env vars expected for Google CSE
ENV_GOOGLE_KEY = "GOOGLE_CSE_KEY"
ENV_GOOGLE_CX = "GOOGLE_CSE_CX"