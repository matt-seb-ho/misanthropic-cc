#!/bin/bash
# Basic usage examples for Claude Code + vLLM
set -e
cd "$(dirname "$0")/.."

echo "=== Example 1: Simple coding task ==="
./run.sh "Write a Python function that checks if a number is prime"

echo ""
echo "=== Example 2: File analysis ==="
./run.sh "Read the README.md file and summarize it in 3 bullet points"

echo ""
echo "=== Example 3: Multi-step task ==="
./run.sh "Create a directory called /tmp/demo, write a Python calculator script there, then run it with 2+3"
