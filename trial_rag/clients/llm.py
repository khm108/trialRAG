from __future__ import annotations
from typing import Optional


try:
    from openai import OpenAI # pip install openai>=1.0.0
except Exception:
    OpenAI = None # type: ignore


class LLMClient:
    def __init__(self, model: str, temperature: float = 0.2):
        if OpenAI is None:
            raise RuntimeError(
                "openai package not available. Install `pip install openai`.\n"
                "Or replace LLMClient with your own inference client."
            )
        self.client = OpenAI()
        self.model = model
        self.temperature = temperature


    def chat(self, system: str, user: str, *, json_mode: bool = False, max_tokens: int = 1200) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            temperature=self.temperature,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            max_tokens=max_tokens,
            response_format={"type": "json_object"} if json_mode else None,
        )
        
        print("==LLM 응답==")  # DEBUG
        print(resp.choices[0].message.content)  # DEBUG
        
        return resp.choices[0].message.content or ""