"""
Interactive demo — single optimized agent turn.
Shows the full Mem0 → Ollama → JSON contract loop with live console output.

Usage:
    python demo.py
    python demo.py --task "Generate a FastAPI endpoint for ML metrics"
    python demo.py --seed   # seed Mem0 first, then run
"""

from __future__ import annotations
import argparse
import json

from config import DEFAULT_USER_ID
from memory_layer import seed_demo_memories, retrieve_context
from agent import build_optimized_messages, run_agent

CYAN  = "\033[96m"
GREEN = "\033[92m"
YELLOW = "\033[93m"
BOLD  = "\033[1m"
DIM   = "\033[2m"
RESET = "\033[0m"


def show_mem0_context(query: str, user_id: str) -> None:
    ctx = retrieve_context(query, user_id=user_id)
    if ctx:
        print(f"\n{YELLOW}{BOLD}[Mem0 retrieved context]{RESET}")
        print(f"{DIM}{ctx}{RESET}")
    else:
        print(f"\n{DIM}[Mem0] No memories found for this user yet. Run with --seed first.{RESET}")


def show_prompt_breakdown(messages: list[dict], token_est: int) -> None:
    print(f"\n{CYAN}{BOLD}[Prompt breakdown]{RESET}")
    for m in messages:
        role   = m["role"].upper()
        tokens = len(m["content"]) // 4
        print(f"  {DIM}{role:<10}{RESET}  ~{tokens:>5} tokens  │  {m['content'][:80].replace(chr(10), ' ')}…")
    print(f"  {'TOTAL':<10}  ~{token_est:>5} tokens")


def main(task: str, seed: bool, user_id: str) -> None:
    print(f"\n{BOLD}{'─'*70}{RESET}")
    print(f"{BOLD}  Context-Aware Adaptive Agent — Single Turn Demo{RESET}")
    print(f"{BOLD}{'─'*70}{RESET}")
    print(f"  Task: {task}")
    print(f"  User: {user_id}")

    if seed:
        print(f"\n{YELLOW}[setup] Seeding Mem0 memories…{RESET}")
        seed_demo_memories(user_id)

    show_mem0_context(task, user_id)

    messages, token_est = build_optimized_messages(task, user_id)
    show_prompt_breakdown(messages, token_est)

    print(f"\n{GREEN}{BOLD}[Ollama] Sending request (JSON contract + retry enabled)…{RESET}")
    result = run_agent(task, user_id=user_id)

    print(f"\n{GREEN}{BOLD}[Result]{RESET}")
    print(f"  TTFT:    {result.ttft_ms:.0f} ms")
    print(f"  Total:   {result.total_ms:.0f} ms")
    print(f"  Tokens:  {result.output_tokens}")

    if result.parsed:
        print(f"\n  {GREEN}✓ JSON parsed successfully{RESET}")
        print(f"  file:    {result.parsed.get('file_path', 'n/a')}")
        print(f"  lang:    {result.parsed.get('language', 'n/a')}")
        print(f"  explain: {result.parsed.get('explanation', '')}")
        print(f"\n{DIM}{'─'*70}")
        print(result.parsed.get("code", "")[:600])
        print(f"{'─'*70}{RESET}")
    else:
        print(f"  Raw output:\n{result.content[:400]}")

    print(f"\n{YELLOW}[Mem0] Writeback complete — preferences updated for next session.{RESET}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Optimized agent demo")
    parser.add_argument(
        "--task", default="Generate a React TypeScript card component that shows TTFT and token count metrics with dark theme and CSS modules.",
        help="Generation task"
    )
    parser.add_argument("--seed",   action="store_true", help="Seed Mem0 with demo preferences first")
    parser.add_argument("--user",   default=DEFAULT_USER_ID, help="Mem0 user ID")
    args = parser.parse_args()

    main(args.task, seed=args.seed, user_id=args.user)
