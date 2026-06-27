#!/usr/bin/env bash
# post-create.sh — 容器创建后一次性安装 (Codespaces spike)
#
# 目的:把 AgentEval 在 Codespace 里跑起来需要的两样东西装好:
#   1. uv (Python 包管理) + 项目依赖
#   2. copilot CLI (LLM 大脑) —— 官方 npm 包 @github/copilot
# 不做认证:认证是 spike 要实测的部分(测 A 开箱 / 测 B device-flow),见 CODESPACES_SPIKE.md。
set -euo pipefail

echo "[post-create] 安装 uv ..."
curl -LsSf https://astral.sh/uv/install.sh | sh
# uv 装到 ~/.local/bin,确保本 shell 能找到
export PATH="$HOME/.local/bin:$PATH"

echo "[post-create] uv sync (装项目依赖) ..."
uv sync

echo "[post-create] 安装 copilot CLI (npm @github/copilot) ..."
npm install -g @github/copilot

echo "[post-create] 版本核对:"
copilot --version || echo "  copilot 未就绪"
uv --version

echo "[post-create] 完成。下一步:在终端按 CODESPACES_SPIKE.md 跑 测A/测B 验证认证。"
