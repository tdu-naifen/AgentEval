"""copilot environment helper — make copilot authenticate non-interactively.

Purpose: build the subprocess environment used by BOTH copilot transports
(`copilot_acp.py`, `copilot_oneshot.py`) so they work even when copilot's own
interactive login is stale.

Interview concept: *credential plumbing for a subprocess "model provider."*
A recurring real-world failure is "it works in my terminal but not from my
service" because the child process doesn't inherit the right auth. Here the
brain is the `copilot` CLI; we feed it a token the same way a service would.

Where it sits in the loop: a precondition for Reason (the LLM call). If this is
wrong, every stage that calls the model fails identically — so we isolate it.

Build-day finding (see spikes/): on this machine `gh`'s token was invalid and
copilot logged "No authentication information found", yet a VALID GitHub OAuth
token lived in ~/.config/github-copilot/apps.json. Exporting it via
COPILOT_GITHUB_TOKEN/GITHUB_TOKEN fixed both transports. If copilot is already
logged in normally, these vars are simply redundant.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache

# Standard location the GitHub Copilot toolchain writes its OAuth token to.
_APPS_JSON = os.path.expanduser("~/.config/github-copilot/apps.json")


@lru_cache(maxsize=1)
def _token_from_apps_json() -> str | None:
    """Read the Copilot OAuth token from the well-known apps.json, if present.

    Why a fallback file and not just env: copilot's interactive login can go
    stale (token rotated, different shell), but the toolchain's own apps.json
    is usually still valid. Reading it lets demos run without a manual re-login.
    Cached because it is pure filesystem state that won't change mid-process.
    Returns None (never raises) so a missing/garbled file degrades gracefully —
    copilot may still have its own valid session.
    """
    try:
        with open(_APPS_JSON) as f:
            data = json.load(f)
    except (OSError, ValueError):
        return None
    # Shape: {"github.com:<appid>": {"oauth_token": "...", "scopes": [...]}}
    for entry in data.values():
        tok = entry.get("oauth_token") if isinstance(entry, dict) else None
        if tok:
            return tok
    return None


def copilot_env() -> dict[str, str]:
    """Return an environment dict for spawning copilot with auth guaranteed.

    Strategy (least-surprise): start from the real process environment so the
    child inherits PATH etc., then ONLY fill in token vars that are missing.
    We never overwrite a token the user explicitly set — their choice wins.
    """
    env = dict(os.environ)
    # If the user already exported a token, respect it and do nothing.
    already = any(env.get(k) for k in ("COPILOT_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"))
    if already:
        return env
    tok = _token_from_apps_json()
    if tok:
        # Set the canonical copilot var plus GITHUB_TOKEN as a belt-and-braces
        # fallback (copilot accepts several; see `copilot help`).
        env["COPILOT_GITHUB_TOKEN"] = tok
        env["GITHUB_TOKEN"] = tok
    return env
