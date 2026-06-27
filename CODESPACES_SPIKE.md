# Codespaces × copilot CLI — 认证链路验证 (spike)

> 目标:验证「浏览器 → 用户自己的 Copilot」这条链路。范围只验证**认证**,不做 UI/Streamlit/落地页。
> 隔离:在 git worktree `worktree-codespaces-spike` 上做,不碰主工作区。

## 核心问题(唯一未知)

Codespace 容器里的 `copilot` CLI 能否认证并驱动 Copilot 推理?需不需要用户手动 `copilot login`?

链路其余部分都是已知能跑的:Streamlit / 端口转发 / `llm.py` spawn `copilot` 子进程(本地已验证)。

## 已确认的事实(来自 `copilot login --help` + `copilot help environment` + 本地 apps.json)

1. **copilot 按优先级读 token 环境变量**:`COPILOT_GITHUB_TOKEN` → `GH_TOKEN` → `GITHUB_TOKEN`。
   现有 `00_shared/_copilot_env.py` 正是靠这个:从 `~/.config/github-copilot/apps.json` 读 OAuth token 注入这些变量。
2. **支持的 token 类型**(关键约束):
   - v2 细粒度 PAT,需 **"Copilot Requests"** 权限
   - **Copilot CLI app** 的 OAuth token
   - **gh CLI app** 的 OAuth token
   - ❌ classic PAT (`ghp_`) 不支持
3. **本地 apps.json 里的 token**:scopes = `['repo','workflow']`,user = `tdu-naifen` —— 是 Copilot CLI app 的 OAuth token,所以本地能跑。
4. **`copilot login` = OAuth device flow**:终端跑,出一个 code,浏览器输入授权。适合 headless,但需要用户手动一步。

## 核心风险(必须实测,不能假设)

**Codespace 默认注入的 `GITHUB_TOKEN` 大概率驱动不了 Copilot。** 它是仓库级 Actions token,既不是 v2 PAT(带 Copilot Requests),也不是 OAuth app token。copilot 会读到它,但调推理时很可能被拒。

→ 所以「开箱即用」不一定成立。真正可靠的是 device-flow 手动登录一次。

## 验证计划(在真 Codespace 里跑)

1. 最小 `.devcontainer/devcontainer.json`:Python 3.12 + uv + 装 copilot CLI。
2. 开 Codespace,在终端依次测:
   - **测 A(开箱)**:不做任何登录,直接 `uv run python 00_shared/llm.py`(或一个最小 ask)。看 copilot 用注入的 `GITHUB_TOKEN` 能否成功。
     - 成功 → 「点开即用」成立,最理想。
     - 失败(预期可能) → 记录报错,进测 B。
   - **测 B(device-flow)**:`copilot login` → 浏览器授权 → 再跑同一个 ask。
     - 成功 → 链路成立,代价是「首次手动登录一次」。
   - **测 C(可选)**:用户给一个带 "Copilot Requests" 的 v2 PAT,设成 `COPILOT_GITHUB_TOKEN` secret → 能否无交互直接用。
3. 结论写回这里:哪条成立、README 该怎么写、落地页按钮点开后要不要提示登录。

## 本地等价验证结果(已跑,2026-06-27)

在 worktree 里用本地 copilot 1.0.65 做了 Codespace 各场景的等价测试,机制已证明:

| 场景 | 本地等价做法 | 结果 |
|---|---|---|
| **测 A(开箱/靠 stored login)** | 不设任何 token 变量,直接 `copilot -p` | ❌ `Error: No authentication information found` |
| **测 C(注入合格 token)** | 仅 `COPILOT_GITHUB_TOKEN=<gho_ OAuth token>` 注入,不依赖文件 | ✅ copilot 回 `PONG`,零交互 |

关键证据:注入的是一个 **40 字符 `gho_` OAuth token**(官方 `copilot login --help` 明确支持「Copilot CLI app / gh app 的 OAuth token」),纯 env 注入即认证成功。`check_auth.py` 是可复跑的验证脚本。

## 结论(已确定的部分)

1. **headless 链路成立**:只要给 copilot 一个合格 token(`COPILOT_GITHUB_TOKEN`),它在容器里全程零交互就能跑推理。`llm.py` spawn 子进程的现有代码一行不用改。
2. **「点开即用」大概率不成立**:Codespace 默认注入的 `GITHUB_TOKEN` 是仓库级 Actions token,**不是** OAuth app token / 带 "Copilot Requests" 的 v2 PAT,类型不对——等同测 A,预期失败。这一条仍需在真 Codespace 里最终确认(本地只能证明"token 类型不对就会失败")。
3. **可靠形态 = 用户提供一个合格 token**:两种来源都行——
   - **device-flow**:进 Codespace 后终端 `copilot login` 一次(浏览器授权),token 存进 `~/.copilot/`,之后能用。
   - **Codespace secret**:用户在 GitHub 设一个 v2 PAT(勾 "Copilot Requests")为 `COPILOT_GITHUB_TOKEN` secret → 容器启动即注入 → 真·零交互。`devcontainer.json` 已把这个变量透传。

## 真 Codespace 里只剩一个待确认项

测 A 到底是不是失败(默认 `GITHUB_TOKEN` 能否驱动 Copilot)。无论结果如何,测 C 路径已证明可用作兜底,所以链路整体是通的。

## 落地建议(给用户体验/README)

- 落地页「Open in Codespaces」按钮 → 进容器 → **首次 `copilot login` 一次**(最稳,人人可用,不需要预先准备 PAT)。
- 进阶用户:配 `COPILOT_GITHUB_TOKEN` secret → 真·点开即用。
- 二者都不碰别人的 token、不违反 ToS——每人在自己的容器里用自己的 Copilot 身份。
