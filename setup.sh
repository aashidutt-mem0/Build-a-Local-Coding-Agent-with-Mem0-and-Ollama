#!/usr/bin/env bash
# Setup: Ollama + Mem0 Platform
# Run: bash setup.sh

set -e
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Ollama + Mem0 — Environment Setup"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

# 1. Ollama
echo "[1/4] Installing Ollama…"
if ! command -v ollama &>/dev/null; then
    brew install ollama
else
    echo "  Ollama already installed: $(ollama --version)"
fi

# 2. Pull Gemma model
echo "[2/4] Pulling model (this downloads ~3-5GB, grab a coffee)…"
echo "  Trying gemma3:4b first — change MODEL_ID in config.py if you prefer a different size."
ollama pull gemma3:4b

# 3. Python venv
echo "[3/4] Creating virtualenv…"
python3.11 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip --quiet

# 4. Python deps
echo "[4/4] Installing Python dependencies…"
pip install openai mem0ai --quiet

echo ""
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  Setup complete."
echo ""
echo "  Before running, set your Mem0 API key:"
echo "     export MEM0_API_KEY=your_key_here"
echo "  Get a free key at https://mem0.ai"
echo ""
echo "  Start Ollama (stays running in background):"
echo "     ollama serve"
echo ""
echo "  Run the interactive demo:"
echo "     source .venv/bin/activate && python demo.py --seed"
echo ""
echo "  Run the full benchmark:"
echo "     python benchmark.py --runs 3"
echo ""
echo "  To swap to a different Gemma size:"
echo "     ollama pull gemma3:12b"
echo "     MODEL_ID=gemma3:12b python benchmark.py"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
