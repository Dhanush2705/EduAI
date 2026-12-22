import json
import re
from typing import Any, Optional
import requests
from config import settings


class AIService:
    """
    Unified multi-provider LLM service supporting:
    - OpenAI Chat Completions API (when OPENAI_API_KEY is set)
    - Google Gemini REST API (when GEMINI_API_KEY is set; no extra SDK needed)
    - Graceful local RAG fallback when no API key is configured
    """

    def __init__(self):
        self.provider = "local-rag"
        self.model = "local-extractive-v2"
        self.openai_client = None

        if settings.GEMINI_API_KEY:
            self.provider = "gemini"
            self.model = settings.LLM_MODEL_GEMINI
        elif settings.OPENAI_API_KEY:
            self.provider = "openai"
            self.model = settings.LLM_MODEL_OPENAI
            try:
                from openai import OpenAI
                self.openai_client = OpenAI(api_key=settings.OPENAI_API_KEY)
            except Exception:
                self.openai_client = None

    def get_status(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "mode": "llm" if self.provider in ("openai", "gemini") else "local-rag",
            "model": self.model,
            "llm_configured": self.provider in ("openai", "gemini"),
        }

    def get_mode(self) -> str:
        return "llm" if self.provider in ("openai", "gemini") else "local-rag"

    def generate_text(self, prompt: str, system_prompt: str = "", temperature: float = 0.4, max_tokens: int = 2500) -> str:
        if self.provider == "gemini" and settings.GEMINI_API_KEY:
            try:
                url = f"https://generativelanguage.googleapis.com/v1beta/models/{settings.LLM_MODEL_GEMINI}:generateContent"
                headers = {"Content-Type": "application/json", "x-goog-api-key": settings.GEMINI_API_KEY}
                payload: dict[str, Any] = {
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": temperature, "maxOutputTokens": max_tokens},
                }
                if system_prompt:
                    payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
                resp = requests.post(url, headers=headers, json=payload, timeout=45)
                if resp.status_code == 200:
                    data = resp.json()
                    candidates = data.get("candidates", [])
                    if candidates:
                        parts = candidates[0].get("content", {}).get("parts", [])
                        return "".join(p.get("text", "") for p in parts).strip()
            except Exception as e:
                print(f"[AIService] Gemini call failed, falling back to local-rag: {e}")

        if self.provider == "openai" and settings.OPENAI_API_KEY:
            try:
                messages = []
                if system_prompt:
                    messages.append({"role": "system", "content": system_prompt})
                messages.append({"role": "user", "content": prompt})

                if self.openai_client:
                    resp = self.openai_client.chat.completions.create(
                        model=settings.LLM_MODEL_OPENAI,
                        messages=messages,
                        temperature=temperature,
                        max_tokens=max_tokens,
                    )
                    return (resp.choices[0].message.content or "").strip()

                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {settings.OPENAI_API_KEY}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": settings.LLM_MODEL_OPENAI,
                        "messages": messages,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    },
                    timeout=45,
                )
                if resp.status_code == 200:
                    return resp.json()["choices"][0]["message"]["content"].strip()
            except Exception as e:
                print(f"[AIService] OpenAI call failed, falling back to local-rag: {e}")

        return ""

    def generate_json(self, prompt: str, system_prompt: str = "", temperature: float = 0.3) -> Optional[Any]:
        raw = self.generate_text(
            prompt=prompt + "\n\nRespond ONLY with valid JSON. Do not wrap in markdown commentary.",
            system_prompt=system_prompt,
            temperature=temperature,
        )
        if not raw:
            return None
        return _extract_json(raw)


def _extract_json(text: str) -> Optional[Any]:
    text = text.strip()
    # Strip markdown code fences
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence_match:
        text = fence_match.group(1).strip()

    try:
        return json.loads(text)
    except Exception:
        pass

    # Attempt finding first JSON object or array
    for open_ch, close_ch in [("[", "]"), ("{", "}")]:
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except Exception:
                continue
    return None


ai_service = AIService()
