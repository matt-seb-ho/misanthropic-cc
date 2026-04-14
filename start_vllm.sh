#!/bin/bash
# Start vLLM server for use with Claude Code
#
# Usage:
#   ./start_vllm.sh                          # Qwen3-8B on GPU 0
#   ./start_vllm.sh --model Qwen/Qwen3-32B  # Different model
#   ./start_vllm.sh --gpus 0,1              # Specific GPUs
#   ./start_vllm.sh --port 30002            # Custom port

set -e

# Defaults
MODEL="${MODEL:-Qwen/Qwen3-8B}"
MODEL_NAME="${MODEL_NAME:-qwen3-8b}"
PORT="${PORT:-30001}"
GPUS="${GPUS:-0}"
MAX_LEN="${MAX_LEN:-131072}"
GPU_UTIL="${GPU_UTIL:-0.95}"
TOOL_PARSER="${TOOL_PARSER:-hermes}"

# Parse arguments
while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2 ;;
        --model-name) MODEL_NAME="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --gpus) GPUS="$2"; shift 2 ;;
        --max-len) MAX_LEN="$2"; shift 2 ;;
        --tool-parser) TOOL_PARSER="$2"; shift 2 ;;
        --help|-h)
            echo "Usage: $0 [OPTIONS]"
            echo ""
            echo "Options:"
            echo "  --model MODEL         HuggingFace model ID (default: Qwen/Qwen3-8B)"
            echo "  --model-name NAME     Served model name (default: qwen3-8b)"
            echo "  --port PORT           Server port (default: 30001)"
            echo "  --gpus GPUS           GPU indices, comma-separated (default: 0)"
            echo "  --max-len N           Max context length (default: 131072)"
            echo "  --tool-parser PARSER  Tool call parser: hermes, llama3_json, internlm (default: hermes)"
            echo ""
            echo "Examples:"
            echo "  $0                                    # Qwen3-8B on GPU 0"
            echo "  $0 --model Qwen/Qwen3-32B --gpus 0,1 # Qwen3-32B on 2 GPUs"
            echo "  $0 --model deepseek-ai/DeepSeek-V3 --gpus 0,1,2,3"
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# Count GPUs for tensor parallelism
IFS=',' read -ra GPU_ARRAY <<< "$GPUS"
TP_SIZE=${#GPU_ARRAY[@]}

echo "=== Starting vLLM Server ==="
echo "  Model:       $MODEL"
echo "  Model Name:  $MODEL_NAME"
echo "  Port:        $PORT"
echo "  GPUs:        $GPUS (TP=$TP_SIZE)"
echo "  Max Context: $MAX_LEN"
echo "  Tool Parser: $TOOL_PARSER"
echo ""

CUDA_VISIBLE_DEVICES="$GPUS" \
VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
python3 -m vllm.entrypoints.openai.api_server \
    --model "$MODEL" \
    --served-model-name "$MODEL_NAME" \
    --port "$PORT" \
    --host 0.0.0.0 \
    --tensor-parallel-size "$TP_SIZE" \
    --enable-auto-tool-choice \
    --tool-call-parser "$TOOL_PARSER" \
    --gpu-memory-utilization "$GPU_UTIL" \
    --max-model-len "$MAX_LEN" \
    "$@"
