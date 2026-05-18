# Langfuse Eval POC

用 Langfuse + LM Studio 本地探索 LLM 应用的 tracing、evaluation、prompt 管理。

## Quick Start

### 1. 启动 Langfuse（一行搞定，直接拉 remote image）

```bash
# 下载官方 docker-compose.yml（不用 clone 整个仓库）
curl -LO https://raw.githubusercontent.com/langfuse/langfuse/main/docker-compose.yml

# 启动所有服务（postgres, clickhouse, redis, minio, langfuse-web, langfuse-worker）
docker compose up -d
```

等 2-3 分钟，`http://localhost:3000` 就能访问了。

> **服务架构**：langfuse-web(:3000) + langfuse-worker(:3030) + postgres + clickhouse + redis + minio
> 
> **注意**：docker-compose.yml 里标了 `# CHANGEME` 的密钥都是默认值，POC 用没问题，生产要改。

### 2. 拿 API Keys

1. 打开 http://localhost:3000
2. 注册账号 → 创建 Project
3. Settings → API Keys → 复制 public key 和 secret key

### 3. 配置环境

```bash
# 设置 Langfuse keys
export LANGFUSE_PUBLIC_KEY="pk-lf-..."
export LANGFUSE_SECRET_KEY="sk-lf-..."

# 安装 Python 依赖
cd langfuse-eval-poc
uv sync
```

### 4. 确保 LM Studio 在跑

LM Studio → 加载模型 → Start Server（默认端口 1234）

`config.yaml` 里 `active_provider: lmstudio` 已经配好了，model 名按你实际加载的改。

---

## Examples

按顺序跑，由浅入深。每个跑完去 Langfuse UI 看效果。

| # | 文件 | Langfuse 功能 | 你会学到 |
|---|------|--------------|---------|
| 1 | `01_basic_tracing.py` | Tracing | `@observe()` 装饰器、嵌套 span、UI 查看调用链 |
| 2 | `02_agent_tracing.py` | Tracing | Agent 循环 + tool call 追踪、复杂调用链可视化 |
| 3 | `03_dataset_eval.py` | Datasets + Scoring | 创建 dataset、批量 eval、打分、跨 run 对比 |
| 4 | `04_llm_as_judge.py` | Evaluation | 用 LLM 给 LLM 打分、多维度自动评分管道 |
| 5 | `05_prompt_management.py` | Prompts | 版本化 prompt、label 管理、A/B 对比效果 |

```bash
uv run python examples/01_basic_tracing.py
uv run python examples/02_agent_tracing.py
uv run python examples/03_dataset_eval.py
uv run python examples/04_llm_as_judge.py
uv run python examples/05_prompt_management.py
```

---

## 切换 Provider

编辑 `config.yaml` 的 `active_provider`：

| Provider | 说明 | 前置条件 |
|----------|------|---------|
| `lmstudio` (默认) | 本地 LM Studio | Server 跑在 :1234 |
| `ollama` | 本地 Ollama | `ollama serve` 跑在 :11434 |
| `openai` | OpenAI API | 设置 `OPENAI_API_KEY` |
| `anthropic` | Anthropic API | 设置 `ANTHROPIC_API_KEY` |

所有 provider 都走 OpenAI-compatible 接口，example 代码不用改。

---

## 停止 Langfuse

```bash
docker compose down        # 停止，保留数据
docker compose down -v     # 停止并删除所有数据（重新开始）
```
