#!/bin/bash
# Run Claude Code with a local vLLM-served model
#
# Usage:
#   ./run.sh "Your prompt here"           # Non-interactive
#   ./run.sh                              # Interactive mode
#   ./run.sh --mcp-config mcp.json "..."  # With MCP tools
#
# Environment:
#   VLLM_URL=http://localhost:30001   # vLLM server URL
#   VLLM_MODEL=qwen3-8b              # Model name
#   CLAUDE_BARE=1                     # Use --bare mode (default: on)

set -e

VLLM_URL="${VLLM_URL:-http://localhost:30001}"
VLLM_MODEL="${VLLM_MODEL:-qwen3-8b}"
CLAUDE_BARE="${CLAUDE_BARE:-1}"

# Check vLLM is running
if ! curl -s "$VLLM_URL/v1/models" > /dev/null 2>&1; then
    echo "ERROR: vLLM server not reachable at $VLLM_URL"
    echo "Start it with: ./start_vllm.sh"
    exit 1
fi

# Verify model is loaded
MODEL_ID=$(curl -s "$VLLM_URL/v1/models" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null)
echo "Using model: $MODEL_ID via $VLLM_URL"

# Build Claude Code args
CLAUDE_ARGS=()

# Core env vars to redirect API calls to local vLLM
export ANTHROPIC_BASE_URL="$VLLM_URL"
export ANTHROPIC_API_KEY="dummy"
export ANTHROPIC_AUTH_TOKEN="dummy"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$VLLM_MODEL"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$VLLM_MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$VLLM_MODEL"

CLAUDE_ARGS+=(--model sonnet)

# Bare mode reduces prompt overhead (recommended for <32B models)
if [ "$CLAUDE_BARE" = "1" ]; then
    CLAUDE_ARGS+=(--bare)
fi

# Pass through any extra args (e.g., --mcp-config, --system-prompt)
EXTRA_ARGS=()
PROMPT=""
while [[ $# -gt 0 ]]; do
    case $1 in
        --mcp-config|--system-prompt|--append-system-prompt|--model)
            EXTRA_ARGS+=("$1" "$2"); shift 2 ;;
        --no-bare)
            # Override bare mode
            CLAUDE_ARGS=("${CLAUDE_ARGS[@]/--bare/}"); shift ;;
        -*)
            EXTRA_ARGS+=("$1"); shift ;;
        *)
            PROMPT="$1"; shift ;;
    esac
done

if [ -n "$PROMPT" ]; then
    # Non-interactive mode
    exec claude -p "$PROMPT" \
        "${CLAUDE_ARGS[@]}" \
        "${EXTRA_ARGS[@]}" \
        --dangerously-skip-permissions \
        --output-format text
else
    # Interactive mode
    exec claude \
        "${CLAUDE_ARGS[@]}" \
        "${EXTRA_ARGS[@]}" \
        --dangerously-skip-permissions
fi
