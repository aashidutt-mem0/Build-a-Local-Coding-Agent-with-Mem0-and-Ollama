"""
The optimized agent loop.
Retrieve from Mem0 → build lean prompt → call Ollama with JSON enforcement → writeback.
"""

from __future__ import annotations
from typing import Optional

from config import DEFAULT_USER_ID, STATIC_SYSTEM_RULES
from memory_layer import retrieve_context, writeback_from_response
from inference_client import call_optimized, InferenceResult


def build_optimized_messages(query: str, user_id: str) -> tuple[list[dict], int]:
    """
    Build the 3-block prompt:
      [STATIC system rules] + [Mem0 distilled block] + [current user turn]
    Returns messages and total estimated token count.
    """
    mem_block = retrieve_context(query, user_id=user_id)

    system_content = STATIC_SYSTEM_RULES
    if mem_block:
        system_content += f"\n\n{mem_block}"

    messages = [
        {"role": "system",  "content": system_content},
        {"role": "user",    "content": query},
    ]

    # rough token estimate: 1 token ≈ 4 chars
    token_est = sum(len(m["content"]) // 4 for m in messages)
    return messages, token_est


def run_agent(query: str, user_id: str = DEFAULT_USER_ID) -> InferenceResult:
    messages, _ = build_optimized_messages(query, user_id)
    result = call_optimized(messages, use_guided_json=True)
    writeback_from_response(result.content, user_id=user_id, task=query[:60])
    return result
