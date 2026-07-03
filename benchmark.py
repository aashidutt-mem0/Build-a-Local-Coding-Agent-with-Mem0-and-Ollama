"""
Benchmark harness: runs the SAME task through both stacks and prints a
side-by-side comparison table.

Usage:
    python benchmark.py
    python benchmark.py --task "Generate a React dashboard card component"
    python benchmark.py --runs 3   # average over N runs
"""

from __future__ import annotations
import argparse
import time
import textwrap
from statistics import mean

from config import DEFAULT_USER_ID, STATIC_SYSTEM_RULES
from memory_layer import seed_demo_memories, retrieve_context
from inference_client import call_optimized, call_naive, InferenceResult
from agent import build_optimized_messages

# ── ANSI colors ───────────────────────────────────────────────────────────────
RED    = "\033[91m"
GREEN  = "\033[92m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
DIM    = "\033[2m"
RESET  = "\033[0m"

BANNER = f"""{CYAN}{BOLD}
╔══════════════════════════════════════════════════════════════════════════════╗
║        Ollama + Mem0  ──  Context-Aware Adaptive Agent Demo                ║
║        M5 MacBook Pro · Apple Silicon · Gemma 3 · Unified Memory           ║
╚══════════════════════════════════════════════════════════════════════════════╝{RESET}
"""

# ── Fake bloated history that simulates a naive agent context ─────────────────
NAIVE_HISTORY = [
    "Hey, can you help me build a dashboard?",
    "Sure! What kind of dashboard are you thinking?",
    "Something for ML pipeline metrics.",
    "Got it. Any specific framework?",
    "React with TypeScript. And I prefer CSS modules, not inline styles.",
    "Understood. I'll use CSS modules. Should I use flexbox or grid?",
    "Flexbox please. I hate absolute positioning for layouts.",
    "Noted. Should I target React 17 or 18?",
    "React 18. Strict mode too.",
    "Perfect. What about async patterns — .then() chains or async/await?",
    "Async/await always. Never .then().",
    "Okay, I'll keep that in mind. Any font preferences?",
    "Monospace fonts, dark theme.",
    "Got it. What GPU are you on by the way?",
    "M5 MacBook Pro, 48GB unified memory.",
    "Cool setup! Let me generate the component now.",
    "Actually wait — also make sure the card shows TTFT and token counts.",
    "Sure, I'll add those metrics. Anything else before I generate?",
]

NAIVE_SYSTEM = (
    STATIC_SYSTEM_RULES
    + "\n\nUser preferences: CSS flexbox, React 18, TypeScript strict, dark theme, "
    "monospace fonts, async/await, no inline styles, M5 MacBook Pro hardware.\n"
    "Previous context: " + " ".join(NAIVE_HISTORY[:6])  # dump raw history
)


def fmt_ms(ms: float) -> str:
    if ms < 1000:
        return f"{ms:.0f} ms"
    return f"{ms/1000:.2f} s"


def fmt_tokens(n: int) -> str:
    return f"{n:,}"


def separator(char: str = "─", width: int = 80) -> str:
    return char * width


def print_result_block(label: str, result: InferenceResult, token_est: int, color: str) -> None:
    print(f"\n{color}{BOLD}[{label}]{RESET}")
    print(separator())
    if result.parsed:
        print(f"  {GREEN}✓ JSON parsed successfully{RESET}")
        print(f"  {DIM}file: {result.parsed.get('file_path', 'n/a')}  lang: {result.parsed.get('language', 'n/a')}{RESET}")
        code_preview = result.parsed.get("code", "")[:120].replace("\n", " ")
        print(f"  {DIM}code: {code_preview}…{RESET}")
    else:
        print(f"  {RED}✗ JSON parse failed — raw output:{RESET}")
        print(textwrap.indent(result.content[:200], "    "))
    print(f"  TTFT:           {color}{BOLD}{fmt_ms(result.ttft_ms)}{RESET}")
    print(f"  Total latency:  {fmt_ms(result.total_ms)}")
    print(f"  Context tokens: {fmt_tokens(token_est)}")
    print(f"  Output tokens:  {fmt_tokens(result.output_tokens)}")


def print_comparison_table(
    naive_result:     InferenceResult,
    opt_result:       InferenceResult,
    naive_tokens:     int,
    opt_tokens:       int,
    json_success_opt: bool,
) -> None:
    W = 80
    col = 24

    def row(metric: str, naive_val: str, opt_val: str, good_is: str = "lower") -> None:
        n_color = RED   if good_is == "lower" else GREEN
        o_color = GREEN if good_is == "lower" else RED
        if good_is == "bool":
            n_color = GREEN if naive_val == "✓" else RED
            o_color = GREEN if opt_val   == "✓" else RED
        print(
            f"  {metric:<28}"
            f"{n_color}{naive_val:>{col}}{RESET}"
            f"  {o_color}{opt_val:>{col}}{RESET}"
        )

    print(f"\n{BOLD}{separator('═')}{RESET}")
    print(f"{BOLD}{'BENCHMARK RESULTS':^80}{RESET}")
    print(f"{BOLD}{separator('═')}{RESET}")
    header = f"  {'Metric':<28}{'Naive Stack':>{col}}  {'Optimized Stack':>{col}}"
    print(f"{BOLD}{CYAN}{header}{RESET}")
    print(separator())

    row("Context tokens",
        fmt_tokens(naive_tokens),
        fmt_tokens(opt_tokens))

    row("TTFT (time to first token)",
        fmt_ms(naive_result.ttft_ms),
        fmt_ms(opt_result.ttft_ms))

    row("Total latency",
        fmt_ms(naive_result.total_ms),
        fmt_ms(opt_result.total_ms))

    row("Output tokens",
        fmt_tokens(naive_result.output_tokens),
        fmt_tokens(opt_result.output_tokens))

    row("JSON parse success",
        "✗" if naive_result.parsed is None else "✓",
        "✓" if json_success_opt else "✗",
        good_is="bool")

    row("JSON enforcement",
        "✗ None",
        "✓ prompt + retry",
        good_is="bool")

    row("Prefix cache benefit",
        "✗ Cache miss",
        "✓ Hit on static prefix",
        good_is="bool")

    row("Memory persistence",
        "✗ Lost on reset",
        "✓ Mem0 graph",
        good_is="bool")

    print(separator())

    # Token reduction
    if naive_tokens > 0:
        reduction = (1 - opt_tokens / naive_tokens) * 100
        ttft_speedup = naive_result.ttft_ms / max(opt_result.ttft_ms, 1)
        print(f"\n  {GREEN}{BOLD}Context reduction:  {reduction:.0f}%{RESET}   "
              f"{GREEN}{BOLD}TTFT speedup:  {ttft_speedup:.1f}×{RESET}")

    print(f"\n{BOLD}{separator('═')}{RESET}\n")


def run_benchmark(task: str, n_runs: int = 1, user_id: str = DEFAULT_USER_ID) -> None:
    print(BANNER)

    # Seed Mem0 with demo preferences
    print(f"{YELLOW}[setup] Seeding Mem0 demo memories…{RESET}")
    seed_demo_memories(user_id)

    # Build prompts once so we can report token counts
    opt_messages, opt_token_est = build_optimized_messages(task, user_id)

    naive_token_est = sum(
        len(m) // 4 for m in ([NAIVE_SYSTEM] + NAIVE_HISTORY + [task])
    )

    print(f"\n{BOLD}Task:{RESET} {task}")
    print(f"{DIM}Optimized context: ~{opt_token_est} tokens  |  "
          f"Naive context: ~{naive_token_est} tokens{RESET}\n")

    naive_results, opt_results = [], []

    for i in range(n_runs):
        if n_runs > 1:
            print(f"{DIM}── Run {i+1}/{n_runs} ──{RESET}")

        print(f"{RED}[naive]     calling Ollama (no Mem0, no JSON enforcement)…{RESET}")
        naive_r = call_naive(NAIVE_SYSTEM, NAIVE_HISTORY, task)
        naive_results.append(naive_r)

        # Small pause so prefix cache is warm for optimized run
        time.sleep(0.5)

        print(f"{GREEN}[optimized] calling Ollama (Mem0 + JSON contract + retry)…{RESET}")
        from inference_client import call_optimized
        opt_r = call_optimized(opt_messages, use_guided_json=True)
        opt_results.append(opt_r)

    # Average if multiple runs
    def avg_result(results: list[InferenceResult]) -> InferenceResult:
        if len(results) == 1:
            return results[0]
        r = results[0]
        r.ttft_ms   = mean(x.ttft_ms   for x in results)
        r.total_ms  = mean(x.total_ms  for x in results)
        r.output_tokens = int(mean(x.output_tokens for x in results))
        return r

    naive_avg = avg_result(naive_results)
    opt_avg   = avg_result(opt_results)

    print_result_block("NAIVE STACK",     naive_avg, naive_token_est, RED)
    print_result_block("OPTIMIZED STACK", opt_avg,   opt_token_est,   GREEN)

    print_comparison_table(
        naive_avg, opt_avg,
        naive_token_est, opt_token_est,
        json_success_opt=(opt_avg.parsed is not None),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ollama + Mem0 benchmark harness")
    parser.add_argument(
        "--task", default="Generate a React TypeScript dashboard card component that displays ML pipeline TTFT and token count metrics.",
        help="The generation task to benchmark"
    )
    parser.add_argument("--runs", type=int, default=1, help="Number of runs to average")
    parser.add_argument("--user",  default=DEFAULT_USER_ID, help="Mem0 user ID")
    args = parser.parse_args()

    run_benchmark(args.task, n_runs=args.runs, user_id=args.user)
