# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What This Project Does

This is a thin integration layer that lets you run Claude Code with any alternative LLM — either served locally via vLLM or remotely via OpenRouter. It works because both vLLM and OpenRouter natively support the Anthropic Messages API format. By setting `ANTHROPIC_BASE_URL`, all Claude Code requests are redirected to the configured backend instead of `api.anthropic.com`.

## Architecture

The project has three entry points (two shell, one Python) that all do the same thing: redirect Claude Code's LLM backend.

- **`run.sh`** — Bash CLI wrapper for **vLLM**. Sets env vars, validates the vLLM server is up via curl, then `exec`s into `claude`. Non-interactive mode uses `-p` with `--output-format text`; interactive mode launches `claude` directly.
- **`run_openrouter.sh`** — Bash CLI wrapper for **OpenRouter**. Same structure as `run.sh` but points at `https://openrouter.ai/api` and uses `ANTHROPIC_AUTH_TOKEN` (Bearer token) for auth instead of `ANTHROPIC_API_KEY`. No server health check needed.
- **`claude_code_vllm.py`** — Python API module. Key functions: `run_claude_code()` for vLLM, `run_openrouter()` for OpenRouter (both parse `stream-json` output into a `ClaudeCodeResult` dataclass), `start_vllm_server()` spawns vLLM as a background process, `check_vllm()` polls the `/v1/models` endpoint.

**`start_vllm.sh`** starts the vLLM server with the right flags (`--enable-auto-tool-choice`, `--tool-call-parser`, tensor parallelism from GPU count).

The core mechanism across all entry points: set `ANTHROPIC_BASE_URL` to the backend URL, set all model env vars (`ANTHROPIC_DEFAULT_SONNET_MODEL`, `ANTHROPIC_DEFAULT_OPUS_MODEL`, `ANTHROPIC_DEFAULT_HAIKU_MODEL`) to the target model name. Auth differs by backend: vLLM uses `ANTHROPIC_API_KEY=dummy`, OpenRouter uses `ANTHROPIC_AUTH_TOKEN=<real key>` with `ANTHROPIC_API_KEY=""`.

All scripts run in a subprocess, so environment changes are scoped and don't affect the parent shell's Anthropic credentials.

## Running

```bash
# --- vLLM (local) ---
./start_vllm.sh
./run.sh "your prompt"    # non-interactive
./run.sh                  # interactive

# --- OpenRouter (cloud) ---
export OPENROUTER_API_KEY=sk-or-...
./run_openrouter.sh "your prompt"
OPENROUTER_MODEL=deepseek/deepseek-chat-v3 ./run_openrouter.sh "your prompt"

# --- Python API ---
from claude_code_vllm import run_claude_code, run_openrouter
result = run_claude_code(prompt="...", model="qwen3-8b")
result = run_openrouter(prompt="...", model="qwen/qwen3-8b")
```

## Key Environment Variables

| Variable | Default | Purpose |
|----------|---------|---------|
| `VLLM_URL` | `http://localhost:30001` | vLLM server URL (shell scripts) |
| `VLLM_MODEL` | `qwen3-8b` | Model name served by vLLM |
| `OPENROUTER_API_KEY` | *(required)* | OpenRouter API key |
| `OPENROUTER_MODEL` | `qwen/qwen3-8b` | OpenRouter model ID (`provider/model` format) |
| `CLAUDE_BARE` | `1` | Use `--bare` mode (reduces system prompt from ~43K to ~12K tokens; recommended for <32B models) |

## Model-Specific Notes

- Different models need different `--tool-call-parser` values: `hermes` (Qwen3), `llama3_json` (Llama), `internlm` (InternLM)
- Models need at least 64K context length to work with Claude Code
- `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1` is set automatically to extend context beyond native limits

## No Build/Test/Lint

There is no build system, test suite, or linter configured. The project is a handful of scripts and one Python module with no packaging.
