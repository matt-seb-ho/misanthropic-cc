#!/bin/bash
# Run Claude Code with an OpenRouter-served model
#
# Usage:
#   ./run_openrouter.sh "Your prompt here"                          # Non-interactive
#   ./run_openrouter.sh                                             # Interactive mode
#   OPENROUTER_MODEL=deepseek/deepseek-chat-v3 ./run_openrouter.sh # Different model
#   ./run_openrouter.sh --mcp-config mcp.json "..."                 # With MCP tools
#
# Environment:
#   OPENROUTER_API_KEY=sk-or-...        # Required: your OpenRouter API key
#   OPENROUTER_MODEL=qwen/qwen3-8b     # Model to use (default: qwen/qwen3-8b)
#   CLAUDE_BARE=1                       # Use --bare mode (default: on)

set -e

# Require API key
if [ -z "$OPENROUTER_API_KEY" ]; then
    echo "ERROR: OPENROUTER_API_KEY is not set"
    echo "Get your key at https://openrouter.ai/keys"
    exit 1
fi

OPENROUTER_MODEL="${OPENROUTER_MODEL:-qwen/qwen3-8b}"
CLAUDE_BARE="${CLAUDE_BARE:-1}"

echo "Using model: $OPENROUTER_MODEL via OpenRouter"

# Build Claude Code args
CLAUDE_ARGS=()

# Core env vars to redirect API calls to OpenRouter
export ANTHROPIC_BASE_URL="https://openrouter.ai/api"
export ANTHROPIC_API_KEY=""
export ANTHROPIC_AUTH_TOKEN="$OPENROUTER_API_KEY"
export ANTHROPIC_DEFAULT_SONNET_MODEL="$OPENROUTER_MODEL"
export ANTHROPIC_DEFAULT_OPUS_MODEL="$OPENROUTER_MODEL"
export ANTHROPIC_DEFAULT_HAIKU_MODEL="$OPENROUTER_MODEL"

CLAUDE_ARGS+=(--model sonnet)

# Bare mode reduces prompt overhead (recommended for smaller models)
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
