# astute_rag/llm.py
from typing import List, Dict
import os

class LLM:
    def __init__(self, provider: str, model: str,
                 temperature: float = 0.0, max_tokens: int = 1024):
        self.provider = provider.lower()
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

        if self.provider == "openai":
            # .env는 스크립트에서 load_dotenv로 이미 로드됨
            if not os.getenv("OPENAI_API_KEY"):
                raise RuntimeError("OPENAI_API_KEY not found. Put it in .env or export it.")
            from openai import OpenAI  # pip install openai>=1.40
            self._client = OpenAI()  # 환경변수에서 자동 로드
        elif self.provider == "transformers":
            from transformers import AutoModelForCausalLM, AutoTokenizer
            import torch
            self._tok = AutoTokenizer.from_pretrained(model)
            self._mdl = AutoModelForCausalLM.from_pretrained(
                model, torch_dtype=torch.float16, device_map="auto"
            )
        else:
            raise ValueError("provider must be one of {'openai','transformers'}")

    def chat(self, messages: List[Dict[str, str]]) -> str:
        if self.provider == "openai":
            resp = self._client.chat.completions.create(
                model=self.model, messages=messages,
                temperature=self.temperature, max_tokens=self.max_tokens,
            )
            return resp.choices[0].message.content.strip()

        # transformers: 간단 chat 래핑
        prompt = ""
        for m in messages:
            role, content = m["role"], m["content"]
            if role == "system":
                prompt += f"<|system|>\n{content}\n"
            elif role == "user":
                prompt += f"<|user|>\n{content}\n"
            else:
                prompt += f"<|assistant|>\n{content}\n"
        prompt += "<|assistant|>\n"

        input_ids = self._tok(prompt, return_tensors="pt").input_ids.to(self._mdl.device)
        out_ids = self._mdl.generate(
            input_ids,
            max_new_tokens=self.max_tokens,
            do_sample=(self.temperature > 0),
            temperature=max(self.temperature, 1e-6),
        )
        from transformers import AutoTokenizer
        text = self._tok.decode(out_ids[0][input_ids.shape[1]:], skip_special_tokens=True)
        return text.strip()
