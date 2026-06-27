#!/usr/bin/env python3
"""check_auth.py — 最小认证验证 (Codespaces spike)

目的:在一个干净环境里验证 copilot CLI 能否仅凭环境变量 token 完成认证并返回推理结果。
这对应 CODESPACES_SPIKE.md 里的:
  - 测 A:不设任何 token,直接跑 —— 看 Codespace 注入的 GITHUB_TOKEN 够不够。
  - 测 B:`copilot login` 之后跑。
  - 测 C:设了合格 token(COPILOT_GITHUB_TOKEN)后跑。

用法(在 Codespace 终端):
    uv run python .devcontainer/check_auth.py

它做一次最小的 `copilot -p` 调用,打印成功/失败 + 报错首行,方便判断是哪种情况。
不依赖项目其余代码,所以即便 backbone 没装好也能单独验证认证。
"""
from __future__ import annotations

import os
import subprocess
import sys

PROMPT = "Reply with exactly the word: PONG"


def which_token() -> str:
    """报告当前环境里哪个 token 变量被设了(只报名字,不打印值)。"""
    for k in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        if os.environ.get(k):
            return k
    return "(none set — relying on copilot's own stored login)"


def main() -> int:
    print(f"[check_auth] token env var in use: {which_token()}")
    print(f"[check_auth] calling: copilot -p {PROMPT!r} (timeout 60s) ...")
    try:
        proc = subprocess.run(
            ["copilot", "-p", PROMPT, "--silent", "--allow-all-tools"],
            capture_output=True, text=True, timeout=60,
        )
    except FileNotFoundError:
        print("[check_auth] FAIL: copilot binary not found on PATH")
        return 2
    except subprocess.TimeoutExpired:
        print("[check_auth] FAIL: timed out (often an auth prompt blocking headless)")
        return 3

    out = (proc.stdout or "").strip()
    err = (proc.stderr or "").strip()
    if proc.returncode == 0 and out:
        print(f"[check_auth] OK ✅  copilot replied: {out[:80]!r}")
        print("[check_auth] => 认证成功,headless 链路可用。")
        return 0

    print(f"[check_auth] FAIL ❌  exit={proc.returncode}")
    if err:
        print(f"[check_auth] stderr (first line): {err.splitlines()[0][:200]}")
    print("[check_auth] => 这种环境下需要先 `copilot login` 或注入合格 token (见 CODESPACES_SPIKE.md)。")
    return 1


if __name__ == "__main__":
    sys.exit(main())
