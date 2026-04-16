"""Python API for running Claude Code with a local vLLM-served model or OpenRouter.

Usage:
    from claude_code_vllm import run_claude_code, start_vllm_server, run_openrouter

    # Start vLLM (or do it manually via start_vllm.sh)
    start_vllm_server("Qwen/Qwen3-8B", gpus="0,1", port=30001)

    # Run Claude Code with local model
    result = run_claude_code(
        prompt="Write a hello world script",
        model="qwen3-8b",
        vllm_url="http://localhost:30001",
    )
    print(result.output)

    # Run Claude Code via OpenRouter
    result = run_openrouter(
        prompt="Write a hello world script",
        model="qwen/qwen3-8b",
        api_key="sk-or-...",
    )
    print(result.output)
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass


@dataclass
class ClaudeCodeResult:
    """Result from a Claude Code run."""
    success: bool
    output: str = ""
    error: str = ""
    tool_count: int = 0
    duration_ms: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    num_turns: int = 0


def _parse_stream_json(stdout: str) -> dict:
    """Parse Claude Code stream-json output into structured fields."""
    tool_count = 0
    output_text = ""
    is_error = False
    input_tokens = 0
    output_tokens = 0
    num_turns = 0

    for line in stdout.strip().split("\n"):
        if not line.strip():
            continue
        try:
            ev = json.loads(line)
            if ev.get("type") == "assistant":
                msg = ev.get("message", {})
                for b in msg.get("content", []):
                    if b.get("type") == "tool_use":
                        tool_count += 1
                    elif b.get("type") == "text":
                        output_text += b.get("text", "")
                # Per-turn token usage
                usage = msg.get("usage", {})
                input_tokens += usage.get("input_tokens", 0)
                output_tokens += usage.get("output_tokens", 0)
            elif ev.get("type") == "result":
                is_error = ev.get("is_error", False)
                num_turns = ev.get("num_turns", 0)
                # Prefer aggregate usage from result if present
                usage = ev.get("usage", {})
                if usage.get("input_tokens"):
                    input_tokens = usage["input_tokens"]
                if usage.get("output_tokens"):
                    output_tokens = usage["output_tokens"]
        except json.JSONDecodeError:
            pass

    return {
        "tool_count": tool_count,
        "output_text": output_text,
        "is_error": is_error,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "num_turns": num_turns,
    }


def run_claude_code(
    prompt: str,
    model: str = "qwen3-8b",
    vllm_url: str = "http://localhost:30001",
    mcp_config: str | None = None,
    system_prompt: str | None = None,
    bare: bool = True,
    timeout: int = 300,
    cwd: str | None = None,
    extra_args: list[str] | None = None,
) -> ClaudeCodeResult:
    """Run Claude Code with a vLLM-served model.

    Args:
        prompt: The task/prompt for the agent
        model: Model name (must match vLLM's --served-model-name)
        vllm_url: vLLM server URL
        mcp_config: Path to MCP config JSON (optional)
        system_prompt: Custom system prompt (optional)
        bare: Use --bare mode to reduce prompt overhead
        timeout: Max seconds to wait
        cwd: Working directory
        extra_args: Additional claude CLI arguments

    Returns:
        ClaudeCodeResult with success status, output, and tool count
    """
    cmd = [
        "claude", "-p", prompt,
        "--model", "sonnet",
        "--output-format", "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
    ]

    if bare:
        cmd.append("--bare")

    if mcp_config:
        cmd.extend(["--mcp-config", mcp_config])

    if system_prompt:
        cmd.extend(["--append-system-prompt", system_prompt])

    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()
    env.update({
        "ANTHROPIC_BASE_URL": vllm_url,
        "ANTHROPIC_API_KEY": "dummy",
        "ANTHROPIC_AUTH_TOKEN": "dummy",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
    })
    # Remove any real Anthropic keys to prevent accidental API calls
    for k in list(env.keys()):
        if k.startswith("CLAUDE") and k != "CLAUDECODE":
            del env[k]

    start = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=env,
        )

        duration_ms = int((time.time() - start) * 1000)
        parsed = _parse_stream_json(proc.stdout)

        return ClaudeCodeResult(
            success=proc.returncode == 0 and not parsed["is_error"],
            output=parsed["output_text"][:5000],
            error=proc.stderr[:500] if proc.returncode != 0 else "",
            tool_count=parsed["tool_count"],
            duration_ms=duration_ms,
            input_tokens=parsed["input_tokens"],
            output_tokens=parsed["output_tokens"],
            num_turns=parsed["num_turns"],
        )

    except subprocess.TimeoutExpired:
        return ClaudeCodeResult(
            success=False,
            error=f"Timeout after {timeout}s",
            duration_ms=int((time.time() - start) * 1000),
        )
    except Exception as e:
        return ClaudeCodeResult(success=False, error=str(e))


def start_vllm_server(
    model: str = "Qwen/Qwen3-8B",
    model_name: str = "qwen3-8b",
    port: int = 30001,
    gpus: str = "0",
    max_model_len: int = 131072,
    tool_parser: str = "hermes",
    gpu_memory_utilization: float = 0.95,
    wait: bool = True,
    wait_timeout: int = 300,
) -> int:
    """Start a vLLM server in the background.

    Args:
        model: HuggingFace model ID
        model_name: Name to serve the model as
        port: Server port
        gpus: Comma-separated GPU indices
        max_model_len: Maximum context length
        tool_parser: Tool call parser (hermes, llama3_json, internlm)
        gpu_memory_utilization: GPU memory fraction to use
        wait: Wait for server to be ready
        wait_timeout: Max seconds to wait for server

    Returns:
        Server process PID
    """
    gpu_list = gpus.split(",")
    tp_size = len(gpu_list)

    cmd = [
        "python3", "-m", "vllm.entrypoints.openai.api_server",
        "--model", model,
        "--served-model-name", model_name,
        "--port", str(port),
        "--host", "0.0.0.0",
        "--tensor-parallel-size", str(tp_size),
        "--enable-auto-tool-choice",
        "--tool-call-parser", tool_parser,
        "--gpu-memory-utilization", str(gpu_memory_utilization),
        "--max-model-len", str(max_model_len),
    ]

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["VLLM_ALLOW_LONG_MAX_MODEL_LEN"] = "1"

    proc = subprocess.Popen(
        cmd, env=env,
        stdout=open(f"/tmp/vllm_{model_name}.log", "w"),
        stderr=subprocess.STDOUT,
    )

    print(f"vLLM server starting (PID={proc.pid}, model={model}, port={port}, GPUs={gpus})")

    if wait:
        import urllib.request
        for i in range(wait_timeout // 5):
            time.sleep(5)
            try:
                resp = urllib.request.urlopen(f"http://localhost:{port}/v1/models")
                if resp.status == 200:
                    print(f"vLLM ready after ~{(i+1)*5}s")
                    return proc.pid
            except:
                pass
        print(f"Warning: vLLM may not be ready after {wait_timeout}s")

    return proc.pid


def run_openrouter(
    prompt: str,
    model: str = "qwen/qwen3-8b",
    api_key: str | None = None,
    mcp_config: str | None = None,
    system_prompt: str | None = None,
    bare: bool = True,
    timeout: int = 300,
    cwd: str | None = None,
    extra_args: list[str] | None = None,
) -> ClaudeCodeResult:
    """Run Claude Code with an OpenRouter-served model.

    Args:
        prompt: The task/prompt for the agent
        model: OpenRouter model ID (e.g., "qwen/qwen3-8b", "deepseek/deepseek-chat-v3")
        api_key: OpenRouter API key (or set OPENROUTER_API_KEY env var)
        mcp_config: Path to MCP config JSON (optional)
        system_prompt: Custom system prompt (optional)
        bare: Use --bare mode to reduce prompt overhead
        timeout: Max seconds to wait
        cwd: Working directory
        extra_args: Additional claude CLI arguments

    Returns:
        ClaudeCodeResult with success status, output, and tool count
    """
    api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        return ClaudeCodeResult(
            success=False,
            error="No API key provided. Pass api_key or set OPENROUTER_API_KEY env var.",
        )

    cmd = [
        "claude", "-p", prompt,
        "--model", "sonnet",
        "--output-format", "stream-json",
        "--verbose",
        "--dangerously-skip-permissions",
    ]

    if bare:
        cmd.append("--bare")

    if mcp_config:
        cmd.extend(["--mcp-config", mcp_config])

    if system_prompt:
        cmd.extend(["--append-system-prompt", system_prompt])

    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()
    env.update({
        "ANTHROPIC_BASE_URL": "https://openrouter.ai/api",
        "ANTHROPIC_API_KEY": "",
        "ANTHROPIC_AUTH_TOKEN": api_key,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": model,
    })
    # Remove any real Anthropic/Claude keys to prevent accidental API calls
    for k in list(env.keys()):
        if k.startswith("CLAUDE") and k != "CLAUDECODE":
            del env[k]

    start = time.time()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            cwd=cwd,
            env=env,
        )

        duration_ms = int((time.time() - start) * 1000)
        parsed = _parse_stream_json(proc.stdout)

        return ClaudeCodeResult(
            success=proc.returncode == 0 and not parsed["is_error"],
            output=parsed["output_text"][:5000],
            error=proc.stderr[:500] if proc.returncode != 0 else "",
            tool_count=parsed["tool_count"],
            duration_ms=duration_ms,
            input_tokens=parsed["input_tokens"],
            output_tokens=parsed["output_tokens"],
            num_turns=parsed["num_turns"],
        )

    except subprocess.TimeoutExpired:
        return ClaudeCodeResult(
            success=False,
            error=f"Timeout after {timeout}s",
            duration_ms=int((time.time() - start) * 1000),
        )
    except Exception as e:
        return ClaudeCodeResult(success=False, error=str(e))


def check_vllm(url: str = "http://localhost:30001") -> dict | None:
    """Check if vLLM server is running and return model info."""
    import urllib.request
    try:
        resp = urllib.request.urlopen(f"{url}/v1/models")
        data = json.loads(resp.read())
        model = data["data"][0]
        return {
            "id": model["id"],
            "max_model_len": model.get("max_model_len"),
            "url": url,
        }
    except:
        return None
