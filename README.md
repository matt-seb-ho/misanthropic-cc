# Claude Code + vLLM / OpenRouter: Run Claude Code with Any LLM

Run [Claude Code](https://docs.anthropic.com/en/docs/claude-code) (Anthropic's coding agent CLI) with **any model** — served locally via [vLLM](https://github.com/vllm-project/vllm) or remotely via [OpenRouter](https://openrouter.ai/).

Claude Code provides a powerful agent framework with tool calling (Bash, Read, Write, MCP servers, etc.). This project lets you swap out the Anthropic LLM backend with any alternative model while keeping all of Claude Code's agent capabilities.

## How It Works

```
                                    ┌──► vLLM (local) ──► Qwen3 / DeepSeek / Llama / etc.
Claude Code CLI ──HTTP (Messages API)──┤
      │                             └──► OpenRouter (cloud) ──► Any supported model
      ├── Bash tool
      ├── Read/Write tools
      ├── MCP servers (optional)
      └── All standard Claude Code tools
```

**Key insight**: Both vLLM and OpenRouter natively support the Anthropic Messages API format. By setting `ANTHROPIC_BASE_URL` to either a local vLLM server or OpenRouter's API, Claude Code sends all requests there instead of to `api.anthropic.com`. No proxy needed.

## Requirements

- **Claude Code CLI** (v2.0+): `npm install -g @anthropic-ai/claude-code`

**For local inference (vLLM):**
- **vLLM** (v0.6+): `pip install vllm`
- **GPU**: Enough VRAM for your chosen model (e.g., 2x 24GB for 8B models)
- **Model with large context**: Claude Code's system prompt is ~40K tokens. Models need ≥64K context.

**For OpenRouter:**
- **OpenRouter API key**: Get one at https://openrouter.ai/keys

### Recommended Models

| Model | Context | VRAM | Notes |
|-------|:-------:|:----:|-------|
| **Qwen3-8B** | 260K (40K native + YaRN) | 2x 16GB | Best small model — supports tool calling |
| Qwen3-32B | 260K | 2x 40GB | Better quality, same architecture |
| DeepSeek-V3 | 128K | 4x 40GB | Strong coding, large model |
| Llama-3.1-70B | 128K | 4x 40GB | Good general purpose |

## Quick Start (OpenRouter)

No GPU or local server needed — just an API key.

```bash
export OPENROUTER_API_KEY=sk-or-...

# One-liner
./run_openrouter.sh "Write a Python script that prints hello world"

# Interactive mode
./run_openrouter.sh

# Use a different model
OPENROUTER_MODEL=deepseek/deepseek-chat-v3 ./run_openrouter.sh "Fix the bug in main.py"
```

See [OpenRouter's model list](https://openrouter.ai/models) for available models. Model IDs use the `provider/model` format (e.g., `qwen/qwen3-8b`, `deepseek/deepseek-chat-v3`, `google/gemini-2.5-pro-preview`).

## Quick Start (vLLM — Local Inference)

### 1. Start vLLM Server

```bash
# Single GPU (if enough VRAM)
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-8B \
    --served-model-name qwen3-8b \
    --port 30001 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --gpu-memory-utilization 0.95 \
    --max-model-len 131072

# Multi-GPU (recommended for 8B+ models)
CUDA_VISIBLE_DEVICES=0,1 VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
python -m vllm.entrypoints.openai.api_server \
    --model Qwen/Qwen3-8B \
    --served-model-name qwen3-8b \
    --port 30001 \
    --tensor-parallel-size 2 \
    --enable-auto-tool-choice \
    --tool-call-parser hermes \
    --gpu-memory-utilization 0.95 \
    --max-model-len 131072
```

Wait for `INFO: Application startup complete` in the logs.

### 2. Run Claude Code

```bash
# One-liner
./run.sh "Write a Python script that prints hello world"

# Or manually
ANTHROPIC_BASE_URL=http://localhost:30001 \
ANTHROPIC_API_KEY=dummy \
ANTHROPIC_AUTH_TOKEN=dummy \
ANTHROPIC_DEFAULT_SONNET_MODEL=qwen3-8b \
claude -p "Your prompt here" \
    --model sonnet \
    --bare \
    --dangerously-skip-permissions
```

### 3. Interactive Mode

```bash
# Start interactive Claude Code session with local model
./run.sh
```

## Usage

### Basic Script

```bash
# vLLM (local)
./run.sh "Explain this codebase and suggest improvements"
VLLM_MODEL=deepseek-v3 VLLM_PORT=30002 ./run.sh "Fix the bug in main.py"

# OpenRouter (cloud)
./run_openrouter.sh "Explain this codebase and suggest improvements"
OPENROUTER_MODEL=deepseek/deepseek-chat-v3 ./run_openrouter.sh "Fix the bug in main.py"
```

### With MCP Servers

Claude Code's MCP server support works unchanged with both backends:

```bash
./run.sh --mcp-config my_mcp.json "Use the database tool to query users"
./run_openrouter.sh --mcp-config my_mcp.json "Use the database tool to query users"
```

### Programmatic (Python)

```python
from claude_code_vllm import run_claude_code, run_openrouter

# vLLM (local)
result = run_claude_code(
    prompt="Write a sorting algorithm",
    model="qwen3-8b",
    vllm_url="http://localhost:30001",
)
print(result.output)
print(f"Tools used: {result.tool_count}")

# OpenRouter (cloud)
result = run_openrouter(
    prompt="Write a sorting algorithm",
    model="qwen/qwen3-8b",
    api_key="sk-or-...",  # or set OPENROUTER_API_KEY env var
)
print(result.output)
```

## Configuration

### Environment Variables

**vLLM (local):**

| Variable | Default | Description |
|----------|---------|-------------|
| `VLLM_URL` | `http://localhost:30001` | vLLM server URL |
| `VLLM_MODEL` | `qwen3-8b` | Model name (must match `--served-model-name` in vLLM) |
| `VLLM_PORT` | `30001` | vLLM server port |
| `CLAUDE_BARE` | `1` | Use `--bare` mode (recommended for small models) |

**OpenRouter:**

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENROUTER_API_KEY` | *(required)* | Your OpenRouter API key |
| `OPENROUTER_MODEL` | `qwen/qwen3-8b` | OpenRouter model ID (`provider/model` format) |
| `CLAUDE_BARE` | `1` | Use `--bare` mode (recommended for small models) |

### Why `--bare` Mode?

Claude Code's default system prompt includes CLAUDE.md files, memory, hooks, LSP integration, etc. — totaling ~170K characters (~43K tokens). The `--bare` flag strips all of this, reducing the prompt to ~50K characters (~12K tokens). This is critical for models with limited context.

| Mode | Prompt Size | Required Context |
|------|:-----------:|:----------------:|
| Default | ~43K tokens | 128K+ |
| `--bare` | ~12K tokens | 64K+ |

### Model-Specific Notes

**Qwen3-8B**: Use `--tool-call-parser hermes`. The model outputs `<think>` blocks before tool calls (chain-of-thought reasoning). vLLM needs `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` to extend beyond the 40K native context.

**DeepSeek**: Use `--tool-call-parser hermes` or `--tool-call-parser internlm`.

**Llama 3**: Use `--tool-call-parser llama3_json`.

## File Structure

```
claude-code-vllm/
├── README.md              # This file
├── run.sh                 # vLLM wrapper script
├── run_openrouter.sh      # OpenRouter wrapper script
├── start_vllm.sh          # Start vLLM server
├── claude_code_vllm.py    # Python API (vLLM + OpenRouter)
└── examples/
    ├── basic.sh           # vLLM usage examples
    ├── openrouter.sh      # OpenRouter usage examples
    └── with_mcp.sh        # MCP server example
```

## How It Works (Technical Details)

1. **Anthropic Messages API compatibility**: Both vLLM (v0.6+) and OpenRouter implement the `/v1/messages` endpoint that speaks the same protocol as `api.anthropic.com`, including `tool_use` and `tool_result` message types.

2. **`ANTHROPIC_BASE_URL` redirect**: Claude Code reads this env var and sends all HTTP requests to the configured server instead of Anthropic's cloud.

3. **Model name mapping**: `ANTHROPIC_DEFAULT_SONNET_MODEL=<model>` tells Claude Code that when it requests the "sonnet" model tier, use that model ID in the API call.

4. **Authentication**:
   - **vLLM**: `ANTHROPIC_API_KEY=dummy` satisfies Claude Code's auth check. vLLM ignores it.
   - **OpenRouter**: `ANTHROPIC_AUTH_TOKEN=<openrouter-key>` sends the key as a Bearer token (which OpenRouter expects). `ANTHROPIC_API_KEY` is set to empty string to prevent Claude Code from using cached Anthropic credentials.

5. **Tool calling**: vLLM converts the model's tool call output (e.g., Hermes format `<tool_call>...</tool_call>`) into the Anthropic `tool_use` block format. OpenRouter handles this server-side for supported models.

6. **Environment isolation**: Both `run.sh` and `run_openrouter.sh` run in a subprocess — all environment variable changes are scoped to that process. Your shell's existing `ANTHROPIC_API_KEY` and other credentials are never modified, so normal Claude Code usage is unaffected.

## Limitations

- **Context window**: Claude Code's framework overhead is ~12K-43K tokens. Small models (7B) with <64K context may not work.
- **Tool calling quality**: Smaller models make more errors in tool call arguments compared to Claude Opus/Sonnet.
- **No streaming thinking**: Claude Code's thinking/streaming features may not work with all models.
- **No Anthropic features**: Features that require Anthropic's API (prompt caching, citations, etc.) won't work.

## License

Apache 2.0
