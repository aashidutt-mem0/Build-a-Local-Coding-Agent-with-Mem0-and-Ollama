"""
Mem0 Platform memory layer.
Handles retrieve → distill → writeback for a given user session.
"""

from __future__ import annotations

from mem0 import MemoryClient
from config import MEM0_API_KEY, MAX_MEMORY_RESULTS

_mem: MemoryClient | None = None


def get_memory() -> MemoryClient:
    global _mem
    if _mem is None:
        if not MEM0_API_KEY:
            raise EnvironmentError("MEM0_API_KEY is not set.")
        _mem = MemoryClient(api_key=MEM0_API_KEY)
    return _mem


def retrieve_context(query: str, user_id: str) -> str:
    """
    Search Mem0 for relevant memories and return a compact distilled block
    ready to inject into a prompt (sorted for deterministic token ordering).
    """
    results = get_memory().search(query, filters={"user_id": user_id}, limit=MAX_MEMORY_RESULTS)
    if not results:
        return ""
    items = results.get("results", results) if isinstance(results, dict) else results
    facts = sorted(r["memory"] for r in items if r.get("memory"))
    lines = "\n".join(f"- {f}" for f in facts)
    return f"[Persistent Context]\n{lines}"


def writeback_from_response(response_text: str, user_id: str, task: str) -> None:
    """Store a task trace after generation for future preference alignment."""
    fact = f"Task '{task}' completed. Output stored for future preference alignment."
    get_memory().add(fact, user_id=user_id)


def seed_demo_memories(user_id: str) -> None:
    """Pre-load a realistic set of user preferences for the benchmark demo."""
    facts = [
        "User prefers CSS flexbox over absolute positioning for layout.",
        "User targets React 18 with TypeScript strict mode.",
        "User hardware: M5 MacBook Pro, 48GB unified memory.",
        "User avoids inline styles; prefers CSS modules.",
        "User prefers async/await over .then() chains.",
        "User presentation style: dark theme, monospace fonts.",
    ]
    mem = get_memory()
    for f in facts:
        mem.add(f, user_id=user_id)
    print(f"[mem0] Seeded {len(facts)} demo memories for user '{user_id}'")
