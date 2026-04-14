#!/bin/bash
# Example: Claude Code + vLLM + MCP server
# This shows how to use custom MCP tools with a local model
set -e
cd "$(dirname "$0")/.."

# Example MCP config (create your own for your use case)
cat > /tmp/example_mcp.json << 'EOF'
{
  "mcpServers": {
    "example": {
      "command": "node",
      "args": ["/path/to/your/mcp-server.js"],
      "env": {
        "API_KEY": "your-key"
      }
    }
  }
}
EOF

echo "=== Using Claude Code with MCP tools and local model ==="
./run.sh --mcp-config /tmp/example_mcp.json "Use the example tools to do something useful"
