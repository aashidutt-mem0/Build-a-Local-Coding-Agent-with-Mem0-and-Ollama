"""
Ollama inference client (OpenAI-compatible endpoint).
Structured JSON output via schema-in-system-prompt + parse-with-retry.
Ollama does not support vLLM's guided_json extra_body, so we enforce
structure through the prompt and retry once on parse failure.
"""

from __future__ import annotations
import json
import time
from dataclasses import dataclass
from typing import Optional

import openai
from config import OLLAMA_BASE_URL, OLLAMA_API_KEY, MODEL_ID

_client: Optional[openai.OpenAI] = None

CODE_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "code":        {"type": "string"},
        "language":    {"type": "string", "enum": ["tsx", "ts", "py", "js", "css", "sh"]},
        "file_path":   {"type": "string"},
        "explanation": {"type": "string"},
    },
    "required": ["code", "language", "file_path", "explanation"],
}

# Injected at the END of the system message so the model sees the contract last
_JSON_CONTRACT = """
Respond ONLY with a valid JSON object — no markdown, no prose, no code fences.
The JSON must have exactly these keys: "code", "language", "file_path", "explanation".
"language" must be one of: tsx, ts, py, js, css, sh.
"""


@dataclass
class InferenceResult:
    content:       str
    parsed:        Optional[dict]
    prompt_tokens: int
    output_tokens: int
    ttft_ms:       float
    total_ms:      float


def get_client() -> openai.OpenAI:
    global _client
    if _client is None:
        _client = openai.OpenAI(base_url=OLLAMA_BASE_URL, api_key=OLLAMA_API_KEY)
    return _client


def _stream_call(messages: list[dict]) -> InferenceResult:
    """Single streaming call — measures TTFT via first-chunk timing."""
    client = get_client()
    t_start = time.perf_counter()
    first_token_ms = None
    chunks = []

    stream = client.chat.completions.create(
        model=MODEL_ID,
        messages=messages,
        stream=True,
    )

    for chunk in stream:
        if first_token_ms is None:
            first_token_ms = (time.perf_counter() - t_start) * 1000
        delta = chunk.choices[0].delta.content or ""
        chunks.append(delta)

    total_ms = (time.perf_counter() - t_start) * 1000
    content = "".join(chunks).strip()

    # strip accidental markdown fences the model may add anyway
    if content.startswith("```"):
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    prompt_tokens  = len(" ".join(m["content"] for m in messages).split())
    output_tokens  = len(content.split())

    parsed = None
    try:
        parsed = json.loads(content)
        # validate required keys
        if not all(k in parsed for k in CODE_OUTPUT_SCHEMA["required"]):
            parsed = None
    except json.JSONDecodeError:
        pass

    return InferenceResult(
        content=content,
        parsed=parsed,
        prompt_tokens=prompt_tokens,
        output_tokens=output_tokens,
        ttft_ms=first_token_ms or 0,
        total_ms=total_ms,
    )


def call_optimized(messages: list[dict], use_guided_json: bool = True) -> InferenceResult:
    """
    Optimized path: inject JSON schema contract into system prompt,
    call Ollama, retry once on parse failure.
    use_guided_json flag kept for API compatibility with benchmark.py.
    """
    if use_guided_json:
        # Append JSON contract to the system message
        patched = []
        for m in messages:
            if m["role"] == "system":
                patched.append({"role": "system", "content": m["content"] + _JSON_CONTRACT})
            else:
                patched.append(m)
        messages = patched

    result = _stream_call(messages)

    # One retry on parse failure — append a correction turn
    if use_guided_json and result.parsed is None:
        retry_messages = messages + [
            {"role": "assistant", "content": result.content},
            {"role": "user",      "content": "Your response was not valid JSON. Output only the JSON object with keys: code, language, file_path, explanation."},
        ]
        result = _stream_call(retry_messages)

    return result


def call_naive(system_prompt: str, history: list[str], query: str) -> InferenceResult:
    """
    Naive path: dump raw conversation history into context, no JSON enforcement.
    Simulates what a basic agent loop does.
    """
    messages = [{"role": "system", "content": system_prompt}]
    for i, h in enumerate(history):
        role = "user" if i % 2 == 0 else "assistant"
        messages.append({"role": role, "content": h})
    messages.append({"role": "user", "content": query})
    return _stream_call(messages)
