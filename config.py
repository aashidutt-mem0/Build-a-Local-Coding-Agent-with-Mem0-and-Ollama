import os

# ── Ollama server ─────────────────────────────────────────────────────────────
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_API_KEY  = os.getenv("OLLAMA_API_KEY",  "ollama")   # any non-empty string works
MODEL_ID        = os.getenv("MODEL_ID",         "gemma3:4b")

# ── Mem0 Platform ─────────────────────────────────────────────────────────────
MEM0_API_KEY = os.getenv("MEM0_API_KEY", "")

# ── Demo defaults ─────────────────────────────────────────────────────────────
DEFAULT_USER_ID     = "demo_user"
MAX_MEMORY_RESULTS  = 5   # how many Mem0 results to inject per call
STATIC_SYSTEM_RULES = """\
You are a precise code-generation assistant.
Rules:
1. Always respond in valid JSON matching the provided schema exactly.
2. Do not add markdown fences or any text outside the JSON object.
3. Follow user style preferences strictly.
4. Never hallucinate APIs or library names.
"""
