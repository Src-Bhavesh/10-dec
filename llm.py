"""Call the Google Gemini REST API using requests. API key is loaded from .env."""

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

ENV_PATH = Path(__file__).parent / ".env"
load_dotenv(ENV_PATH)

GEMINI_API_URL = "https://generativelanguage.googleapis.com/v1beta/models"


class LLMError(RuntimeError):
    """Simple error carrying an HTTP status code for API responses."""

    def __init__(self, message: str, error_type: str = "llm_error", status_code: int = 502):
        super().__init__(message)
        self.error_type = error_type
        self.status_code = status_code


def get_llm_config() -> dict:
    """Return current model settings without exposing the raw API key."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    return {
        "provider": "google_gemini",
        "model": os.getenv("LLM_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        "temperature": float(os.getenv("LLM_TEMPERATURE", "0.2")),
        "timeout_seconds": int(os.getenv("LLM_TIMEOUT_SECONDS", "30")),
        "api_key_configured": bool(api_key) and api_key != "your_gemini_api_key_here",
    }


def generate_answer(system_prompt: str, user_prompt: str) -> dict:
    """Send prompts to Gemini and return the generated answer text."""
    load_dotenv(ENV_PATH, override=False)
    cfg = get_llm_config()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()

    if not cfg["api_key_configured"]:
        raise LLMError("GEMINI_API_KEY is missing in .env.", "missing_api_key", 503)

    url = f"{GEMINI_API_URL}/{cfg['model']}:generateContent"
    headers = {"Content-Type": "application/json", "x-goog-api-key": api_key}
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {"temperature": cfg["temperature"]},
    }

    try:
        resp = requests.post(url, headers=headers, json=payload, timeout=cfg["timeout_seconds"])
    except requests.Timeout:
        raise LLMError("LLM request timed out. Please try again.", "timeout", 504)
    except requests.RequestException as exc:
        raise LLMError(f"Network error calling Gemini: {exc}", "network_error", 503)

    if resp.status_code in (401, 403):
        raise LLMError("Invalid GEMINI_API_KEY.", "invalid_credentials", 401)
    if resp.status_code == 404:
        raise LLMError(f"Model '{cfg['model']}' not found.", "model_unavailable", 400)
    if resp.status_code == 429:
        raise LLMError("Rate limit exceeded (HTTP 429). Wait and retry.", "rate_limit", 429)
    if resp.status_code >= 400:
        raise LLMError(f"Gemini API error ({resp.status_code}).", "api_error", 502)

    data = resp.json()
    candidates = data.get("candidates") or []
    parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise LLMError("Gemini returned an empty response.", "empty_response", 502)

    return {"text": text, "model": cfg["model"]}
