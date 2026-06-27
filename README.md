# AgentEval — LLM 系统设计面试 Lab

> 一个**能跑 + 能讲**的面试复习仓库。每个文件夹既是一个可运行的 demo，也是一张面试话术卡
> （框架 + 金句 + "为什么不是另一个方案"）。
>
> **LLM 大脑 = GitHub copilot CLL**（通过 `00_shared` 的 facade 调用）——**不需要任何 API key**，
> 不需要 ollama/LM Studio。检索用本地 **dense(fastembed ONNX) + light(BM25)**，向量存在透明的
> numpy store 里。语料是一套合成的 Datadog/SRE 文档，**故意埋了检索碰撞**用来教学。

设计文档（spec）：`docs/superpowers/specs/2026-06-26-agenteval-llm-interview-lab-design.md`
后端契约（每个文件夹都依赖）：`00_shared/API.md`

---

## 怎么跑

```bash
# 任何一个 demo（都用 uv，Python 3.12 venv，约 1 分钟跑完）
uv run python 01_rag_pipeline/run.py
uv run python 02_auto_rag_agent/run.py
uv run python 03_eval_hierarchy/run.py
uv run python 04_autonomous_search_agent/run.py   # 加 --fallback 走快速离线路径
uv run python 05_validation_chain/run.py          # 加 --no-llm-judge 走纯确定性路径
uv run python 06_pipeline_vs_agent/run.py
uv run python 07_safety_guardrails/run.py
```

> 凡是带 agent 的文件夹（02/04/06）都有 **real copilot↔MCP** 主路径 + **观测式 in-process loop**
> 兜底路径（`--fallback`），保证离线也能演示同一套工具与 guardrail。

---

## 文件夹地图 ↔ 面试八大主题

| 文件夹 | 它演示什么 | 一句话金句 | 对应面试笔记 |
|---|---|---|---|
| **00_shared** | 后端：copilot facade（ACP + 一发即弃）、检索栈、MCP 工具服务、语料 + golden set、trace | — | §2 整个闭环的地基 |
| **01_rag_pipeline** | 固定 Ingest→Retrieve→Reason→Validate 管线；**检索 bake-off**（CPU 碰撞）+ chunking 消融 | "检索给事实、推理给判断——而词面'命中'照样能把错的事实喂给推理" | §2、Information Extraction、检索指标、chunking 取舍 |
| **02_auto_rag_agent** | agent 自己决定取什么；**progressive disclosure**（先摘要后正文）+ 动作工具 + guardrail | "先 pipeline，只把'下一步取什么'升级成 agent，并永远给它套上 leash" | Context Gathering、LLM-as-Actor、§4 |
| **03_eval_hierarchy** | 评估金字塔 4 层 + offline/online + **LLM-as-judge 失败模式 + κ 校准** | "judge 让评估能 scale，但它本身有偏——我用人工标注算 κ 校准它" | §5 全部 |
| **04_autonomous_search_agent** | 给工具+目标，模型自己 act 到 **terminal state**；显式终止谓词 + budget | "自主只有在有停止条件时才安全——我先定义终止谓词和预算，再让模型开" | agent 自主性、终止/guardrail、§7 |
| **05_validation_chain** | 校验阶梯 schema→lint→replay(dry-run)→judge→human，带 retry/降级/转人工 | "每一层都比它上面那层在生产里失败更便宜；不收敛就 fail closed 到安全默认 + 人" | Validation §2、§6 |
| **06_pipeline_vs_agent** | 同一任务两种架构，**实测**延迟/成本/可预测性/质量 | "agent 用可预测性、成本、可评估性换灵活——只在真要动态探索的步骤上才付这笔钱" | §4、§7 |
| **07_safety_guardrails** | PII 脱敏、prompt-injection 防护、成本上限、**安全飞轮** | "安全不是开关而是飞轮——每个线上失败变成一条永久回归用例，系统越来越难犯老错" | §6 全部 |

> 这 7 个文件夹刚好把面试的 **八大主题**（§1）全覆盖了：Information Extraction、Context
> Gathering、LLM-as-Actor、Validation、User Interaction、Architecture Choices、Evaluation、
> Safety & Operations。

---

## 埋的检索碰撞（全仓库的教学核心）

`00_shared` 的语料故意制造两种**相反**的失败，让"什么时候用 dense、什么时候用 light"变成可实测的结论：

| Query | light(BM25) 给 | dense 给 | 教训 |
|---|---|---|---|
| `why is my service pegging CPU` | ❌ `cpu_cooler_buying_guide`（词面 `CPU` 碰撞） | ✅ `cpu_saturation_runbook` | **dense 赢在意图**；词面"检索成功"会毒化下游 filter/生成 |
| `error E1342 on shard restart` | ✅ `shard_restart_e1342`（精确稀有 token，大幅领先） | 勉强（把稀有码抹平） | **light 赢在精确/稀有标识符** |
| 两者 → hybrid | — | — | **hybrid(RRF) 两个都不输**（安全默认） |

这正是你提的那个点：词面检索会**返回一篇文档**但上下文语义完全不相关，检索指标看着没问题，filter/答案却崩了。`01_rag_pipeline` 把它实测打印出来。

---

## 开场前 30 秒 checklist（每道设计题都先念一遍）

1. **复述 inputs / outputs**——先确认题目，别急着画框图。
2. **四维 scope**：**user / latency / correctness / cost**——它们决定 pipeline vs agent、模型多大、validation 做到多重。
3. 讲清 **retrieval 与 context 怎么用**（top-k、hybrid、token 预算）。
4. 描述 **validation loop**（schema/lint → 测试/replay → LLM-judge → human）。
5. 覆盖 **evaluation + safety**（golden set 回归 gate + 线上采样 + PII/注入/成本）。
6. 用 **"两周 MVP"** 收尾：Week1 端到端最薄切片 + golden set；Week2 按 eval 迭代；明确**先不做**微调/多模型路由/全自动高风险动作。

> **心法**：*Great answers show structured reasoning, not memorized templates.* 框架是组织思考的
> 脚手架，不是背模板。每个决策都主动说"我往哪拧、换来什么、牺牲什么"。

---

## 技术备注（面试可当谈资）

- **copilot 作为无 key 的 LLM 后端**：`copilot --acp` 跑一个 JSON-RPC stdio server，Python 起子进程驱动它；另有 `copilot -p --output-format json` 一发即弃路径兜底。两条都已端到端验证。
- **Python 3.14 上的 dense embedding**：避开 torch/FAISS（轮子缺失），用 **fastembed(ONNX)**。关键发现：**静态 embedding(model2vec) 会和 BM25 一样在 `CPU` token 上碰撞**——只有 contextual 模型才能演示"dense 赢在意图"。这本身就是个好的面试细节。
- **agent guardrail 在工具层**：步数/token 预算、动作白名单、dry-run、显式 `mark_done` 终止——即便绕过 copilot 的 flag 也仍然生效。
- **build-day flag 坑**（02/04 记录在案）：`-p` 不会自动加载 `.mcp.json`（要 `--additional-mcp-config`）；`--available-tools` 会把 MCP 工具藏掉（改用 `--deny-tool` 做白名单）。

---

## 仓库结构

```
00_shared/        后端（API.md 是契约）：llm facade · retrieval · mcp_tools · corpus · trace
01_…07_…/         七个 demo，每个含 run.py + 聚焦模块 + README.md(面试话术) + notes-map.md
docs/…/specs/     设计 spec
config.yaml       旧 Langfuse POC 的 provider 配置（03 可选接 Langfuse；默认关闭）
```

> 旧的 Langfuse + LM Studio POC 已被本 Lab 取代。`03_eval_hierarchy` 的 trace 可选镜像到
> Langfuse（默认关，不依赖 docker）。
