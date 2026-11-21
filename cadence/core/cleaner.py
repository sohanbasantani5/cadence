"""Fast LLM transcript cleaner with self-correction resolution and automatic dictionary learning."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

import httpx


@dataclass
class CleanResult:
    cleaned_text: str
    new_terms: list[str] = field(default_factory=list)
    used_llm: bool = False
    error: str = ""


SYSTEM_PROMPT = """You are Cadence's ultra-fast dictation editor.
Transform raw speech-to-text transcripts into clean, natural text the user would have typed.

Rules:
1. Resolve mid-sentence self-corrections and restarts automatically:
   - Example: "My name is Sohan Basantani, oh sorry, my name was..." -> keep only the intended correction cleanly.
   - Example: "Send it to Tuesday, actually no, make it Thursday" -> "Send it on Thursday."
2. Remove filler words ("um", "uh", "like", "you know", false starts) while preserving the speaker's exact meaning and tone.
3. Fix grammar, capitalization, and punctuation naturally.
4. Strictly enforce the exact spelling of every term in the User Custom Dictionary when the transcript mentions or approximates it.
5. Extract any NEW proper nouns, product names, technical tools, or uncommon names (e.g., "Claude Code", "Codex", "Parakeet") that are NOT already in the User Custom Dictionary into `new_terms`. Do NOT include common everyday words.
6. Return ONLY valid JSON with two keys:
   {"cleaned_text": "...", "new_terms": ["..."]}
"""


COMPACT_SYSTEM_PROMPT = (
    "Edit speech transcripts into natural typed text. Remove fillers and false starts, "
    "resolve self-corrections, fix grammar/capitalization, and respect the dictionary. "
    'Return only JSON: {"cleaned_text":"...","new_terms":[]}'
)

# Fast non-reasoning Groq models, preferred in order when available on the key.
_FAST_GROQ_MODELS = (
    "llama-3.1-8b-instant",
    "llama-3.3-70b-versatile",
    "gemma2-9b-it",
)


def parse_cleaner_json(raw_content: str, fallback_text: str) -> CleanResult:
    """Safely extract JSON from LLM output even if wrapped in markdown fences."""
    content = raw_content.strip()
    if content.startswith("```"):
        content = re.sub(r"^```(?:json)?\s*", "", content)
        content = re.sub(r"\s*```$", "", content)

    try:
        data = json.loads(content)
        cleaned = str(data.get("cleaned_text", "")).strip() or fallback_text.strip()
        raw_terms = data.get("new_terms", [])
        terms = [
            " ".join(str(t).strip().split())
            for t in raw_terms
            if isinstance(t, str) and 2 <= len(t.strip()) <= 48
        ]
        return CleanResult(cleaned_text=cleaned, new_terms=terms, used_llm=True)
    except (json.JSONDecodeError, TypeError, AttributeError):
        # If the LLM returned plain text instead of JSON, still use it gracefully
        plain = content.strip().strip('"')
        return CleanResult(cleaned_text=plain or fallback_text.strip(), new_terms=[], used_llm=True)


class TranscriptCleaner:
    """Calls an OpenAI-compatible fast LLM endpoint (Groq, Gemini, OpenAI, or Ollama)."""

    def __init__(self) -> None:
        # Persistent HTTP client to eliminate repeated TLS handshake latency
        self._client = httpx.Client(http2=False, timeout=18.0)
        # Groq /models is queried once per session, then cached.
        self._groq_models_checked = False
        self._fast_groq_model: str | None = None

    def _discover_fast_groq_model(self, api_key: str, base_url: str) -> None:
        """Cache a fast non-reasoning model available on the user's key (once)."""
        if self._groq_models_checked:
            return
        self._groq_models_checked = True
        try:
            response = self._client.get(
                f"{base_url}/models",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=4.0,
            )
            response.raise_for_status()
            available = {
                str(item.get("id", ""))
                for item in response.json().get("data", [])
                if isinstance(item, dict)
            }
            for candidate in _FAST_GROQ_MODELS:
                if candidate in available:
                    self._fast_groq_model = candidate
                    return
        except Exception:
            # Never block cleanup on model discovery — keep the configured model.
            pass

    def clean(
        self,
        raw_text: str,
        *,
        dictionary_words: list[str],
        target_app: str,
        settings: dict[str, str],
    ) -> CleanResult:
        raw_text = raw_text.strip()
        if not raw_text:
            return CleanResult(cleaned_text="", new_terms=[], used_llm=False)

        if settings.get("llm_enabled", "true").lower() != "true":
            return CleanResult(cleaned_text=raw_text, new_terms=[], used_llm=False)

        api_key = settings.get("llm_api_key", "").strip()
        base_url = settings.get("llm_base_url", "https://api.groq.com/openai/v1").rstrip("/")
        model = settings.get("llm_model", "llama-3.3-70b-versatile").strip()

        # Groq: query /models ONCE (cached) and prefer a fast non-reasoning model.
        is_groq = "groq" in base_url
        if is_groq and api_key:
            self._discover_fast_groq_model(api_key, base_url)
            if self._fast_groq_model:
                model = self._fast_groq_model

        # Local Ollama doesn't require an API key; cloud endpoints do
        is_local = base_url.startswith(("http://127.0.0.1", "http://localhost"))
        if not api_key and not is_local:
            return CleanResult(
                cleaned_text=raw_text,
                new_terms=[],
                used_llm=False,
                error="No LLM API key configured (saved raw Parakeet transcript).",
            )

        dict_block = ", ".join(dictionary_words[:150]) if dictionary_words else "(none yet)"
        user_prompt = (
            f"Active App: {target_app or 'Unknown'}\n"
            f"User Custom Dictionary: {dict_block}\n"
            f"Raw Transcript:\n{raw_text}"
        )

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        uses_gpt_oss = "gpt-oss" in model
        system_prompt = COMPACT_SYSTEM_PROMPT if uses_gpt_oss else SYSTEM_PROMPT
        payload = {
            "model": model,
            "temperature": 0.1,
            "max_tokens": 300,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }

        # openai/gpt-oss-20b is a reasoning model: keep its thinking short.
        if uses_gpt_oss:
            payload["reasoning_effort"] = "low"

        def _do_request(p: dict) -> CleanResult:
            try:
                resp = self._client.post(f"{base_url}/chat/completions", headers=headers, json=p)
                resp.raise_for_status()
                body = resp.json()
                content = body["choices"][0]["message"]["content"]
                result = parse_cleaner_json(content, fallback_text=raw_text)
                # Filter out words already in the dictionary
                existing_lower = {w.lower() for w in dictionary_words}
                result.new_terms = [t for t in result.new_terms if t.lower() not in existing_lower]
                return result
            except Exception as exc:
                return CleanResult(
                    cleaned_text=raw_text,
                    new_terms=[],
                    used_llm=False,
                    error=f"LLM offline/error ({exc}) — saved raw transcript for Retry.",
                )

        # Try with reasoning_effort first, fallback without it if rejected
        result = _do_request(payload)
        if result.error and is_groq and "reasoning_effort" in payload:
            # Retry without reasoning_effort
            fallback_payload = {k: v for k, v in payload.items() if k != "reasoning_effort"}
            result = _do_request(fallback_payload)
        return result

    def close(self) -> None:
        """Close the persistent HTTP client (called on app shutdown)."""
        try:
            self._client.close()
        except Exception:
            pass
