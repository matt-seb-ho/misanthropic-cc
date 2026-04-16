#!/bin/bash
# Usage examples for Claude Code + OpenRouter
set -e
cd "$(dirname "$0")/.."

# Requires: export OPENROUTER_API_KEY=sk-or-...

echo "=== Example 1: Simple coding task (Qwen3-8B) ==="
./run_openrouter.sh "Write a Python function that checks if a number is prime"

echo ""
echo "=== Example 2: Using a different model ==="
OPENROUTER_MODEL=deepseek/deepseek-chat-v3 \
    ./run_openrouter.sh "Explain the difference between a list and a tuple in Python"

echo ""
echo "=== Example 3: Larger model without bare mode ==="
OPENROUTER_MODEL=anthropic/claude-sonnet-4 CLAUDE_BARE=0 \
    ./run_openrouter.sh "Read the README.md file and summarize it in 3 bullet points"
