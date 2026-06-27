"""copilot_acp.py — persistent JSON-RPC client for `copilot --acp`.

Purpose: spawn `copilot --acp` and drive it over stdio with JSON-RPC 2.0,
holding a persistent session so context survives across turns and so we can
*observe* copilot's own tool-calling loop (each `session/update` notification).

Interview concept: *the agent transport.* A persistent, streaming session is
what turns a stateless "call the model" into "run an agent": the model keeps
memory across steps, streams partial output, and asks the client for
permission/tools mid-turn. This is the substrate the agent folders (02, 04, 06)
build on. Contrast with copilot_oneshot.py (stateless, one process per call).

Where it sits in the loop: the Reason engine for multi-step/agentic demos, and
the place we hook tracing (Surface/Learn) by recording streamed updates.

Maps to spec §3.1 (primary transport) and §3.2 (agent loops run copilot-side,
observed via session/update). Protocol shape verified end-to-end on build day;
see spikes/acp_full_turn.py for the proof and FINDINGS for the wire trace.

Protocol (Agent Client Protocol, JSON-RPC 2.0 over stdio):
    -> initialize {protocolVersion, clientCapabilities}
    <- {protocolVersion, agentCapabilities, authMethods, ...}
    -> session/new {cwd, mcpServers}
    <- {sessionId}
    -> session/prompt {sessionId, prompt:[{type:"text", text}]}
    <~ session/update notifications (streamed):
         update.sessionUpdate == "agent_message_chunk" -> content.text deltas
    <- response to the prompt id: {stopReason:"end_turn"}     # turn complete
The agent may send client-bound REQUESTS mid-turn (e.g.
session/request_permission); we must answer them or the turn stalls.
"""

from __future__ import annotations

import json
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field

# Allow direct execution (`uv run python 00_shared/copilot_acp.py`) for the
# __main__ smoke test AND normal package import. Bootstrap the alias when run
# directly so the relative import below resolves; no-op when imported normally.
if __package__ in (None, ""):
    import importlib
    import pathlib
    import sys

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
    importlib.import_module("00_shared")
    __package__ = "shared"

from ._copilot_env import copilot_env


class ACPError(RuntimeError):
    """Raised on ACP transport failure (spawn, handshake, or turn timeout).

    The facade (llm.py) catches this to fall back to the one-shot transport, so
    it must be distinct from ordinary exceptions.
    """


@dataclass
class _Pending:
    """Bookkeeping for the streamed deltas + final stop reason of one turn."""

    chunks: list[str] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)
    tool_events: list[dict] = field(default_factory=list)
    stop_reason: str | None = None


class CopilotACP:
    """A persistent `copilot --acp` session you can `.ask()` repeatedly.

    Why a class (not a function): the whole point of ACP over one-shot is to keep
    ONE process/session alive so context carries across turns and we can watch
    the agent loop. The object owns the subprocess, a background reader thread,
    and the JSON-RPC id bookkeeping.

    Lifecycle: construct -> start() (lazy, also done on first ask) -> ask()* ->
    close(). Usable as a context manager so demos can't leak the subprocess.

    Trade-off demonstrated: statefulness/observability (this) vs simplicity and
    crash-isolation (one-shot). A live session is more powerful but more moving
    parts — exactly the pipeline-vs-agent tension folder 06 measures.
    """

    def __init__(self, cwd: str = ".", mcp_servers: list[dict] | None = None):
        # cwd is the workspace copilot is allowed to reason about; mcp_servers
        # lets the agent folders attach our MCP tool server to the session.
        # ACP's session/new REQUIRES an absolute path ("Directory path must be
        # absolute"), so we resolve here once rather than trusting the caller.
        import os

        self._cwd = os.path.abspath(cwd)
        self._mcp_servers = mcp_servers or []
        self._proc: subprocess.Popen | None = None
        self._inbox: "queue.Queue[dict]" = queue.Queue()
        self._id = 0
        self._session_id: str | None = None
        self._lock = threading.Lock()  # serialize writes to copilot's stdin

    # -- process / IO plumbing -------------------------------------------------

    def start(self) -> None:
        """Spawn copilot, start the reader thread, and complete the handshake.

        Idempotent: a second call is a no-op so callers don't have to track
        whether the session is up.
        """
        if self._proc is not None:
            return
        try:
            self._proc = subprocess.Popen(
                ["copilot", "--acp"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=copilot_env(),  # inject token (same finding as one-shot)
                text=True,
                bufsize=1,  # line-buffered: we speak newline-delimited JSON
            )
        except (OSError, FileNotFoundError) as e:
            raise ACPError(f"could not spawn `copilot --acp`: {e}") from e

        # Background thread: copilot streams notifications at any time, so we
        # can't just read synchronously after each write. The reader pushes every
        # parsed message onto a thread-safe queue the main thread drains.
        threading.Thread(target=self._reader, daemon=True).start()

        self._initialize()
        self._new_session()

    def _reader(self) -> None:
        """Drain copilot's stdout, parsing one JSON message per line onto inbox."""
        assert self._proc and self._proc.stdout
        for line in self._proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self._inbox.put(json.loads(line))
            except json.JSONDecodeError:
                # Non-JSON line (rare). Keep it for debugging but don't crash.
                self._inbox.put({"_raw": line})

    def _send_request(self, method: str, params: dict) -> int:
        """Send a JSON-RPC request and return its id (response arrives async)."""
        with self._lock:
            self._id += 1
            rid = self._id
            self._write({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
        return rid

    def _send_response(self, req_id, result: dict) -> None:
        """Answer an agent->client request (e.g. a permission prompt)."""
        with self._lock:
            self._write({"jsonrpc": "2.0", "id": req_id, "result": result})

    def _write(self, obj: dict) -> None:
        assert self._proc and self._proc.stdin
        try:
            self._proc.stdin.write(json.dumps(obj) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, ValueError) as e:
            raise ACPError(f"copilot stdin closed: {e}") from e

    # -- handshake -------------------------------------------------------------

    def _initialize(self) -> dict:
        """Perform the ACP `initialize` handshake; returns agent capabilities."""
        rid = self._send_request(
            "initialize",
            {
                "protocolVersion": 1,
                # We don't expose a client filesystem; copilot uses its own tools.
                "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}},
            },
        )
        resp = self._await_response(rid, timeout=20)
        if not resp or "result" not in resp:
            raise ACPError("ACP initialize failed (no result)")
        return resp["result"]

    def _new_session(self) -> None:
        """Create a session and remember its id for subsequent prompts."""
        rid = self._send_request(
            "session/new",
            # mcpServers wires the agent folders' tool server into the session.
            {"cwd": self._cwd, "mcpServers": self._mcp_servers},
        )
        resp = self._await_response(rid, timeout=30)
        result = (resp or {}).get("result") or {}
        sid = result.get("sessionId") or result.get("session_id")
        if not sid:
            raise ACPError(f"session/new returned no sessionId: {json.dumps(resp)[:200]}")
        self._session_id = sid

    # -- the turn loop ---------------------------------------------------------

    def _await_response(self, want_id: int, *, timeout: float, pending: _Pending | None = None) -> dict | None:
        """Block until the JSON-RPC response for `want_id` arrives.

        While waiting we also (a) auto-answer agent->client requests so the turn
        keeps moving, and (b) accumulate streamed `session/update` text into
        `pending` if provided. This single loop is the heart of the transport:
        ACP interleaves our response with notifications and reverse-requests, so
        we must handle all three message kinds off one queue.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                msg = self._inbox.get(timeout=max(0.01, deadline - time.time()))
            except queue.Empty:
                break

            # (1) Is this the response we're blocked on?
            if msg.get("id") == want_id and ("result" in msg or "error" in msg):
                return msg

            # (2) Agent -> client REQUEST (has both method and id): must answer.
            if "method" in msg and "id" in msg:
                self._handle_agent_request(msg, pending)
                continue

            # (3) Notification (method, no id): stream updates / progress.
            if msg.get("method") == "session/update" and pending is not None:
                self._absorb_update(msg.get("params", {}), pending)
                continue
            # Other notifications (available_commands_update, etc.) are ignored.
        return None

    def _handle_agent_request(self, msg: dict, pending: _Pending | None) -> None:
        """Respond to a client-bound request so the turn doesn't deadlock.

        The common one is `session/request_permission` (copilot wants to run a
        tool). Demos are headless and run with trust, so we auto-approve, but we
        record the event so a trace can show the agent asked. WHY auto-approve:
        the guardrails in this lab live in the tool layer and copilot flags
        (spec §3.2), not in interactive prompts a script can't answer.
        """
        method = msg.get("method", "")
        if pending is not None:
            pending.tool_events.append({"request": method, "params": msg.get("params")})

        if method == "session/request_permission":
            options = (msg.get("params") or {}).get("options", []) or []
            # Prefer an explicit "allow once" / "allow" option; else first option.
            choice = next(
                (o for o in options
                 if o.get("kind") == "allow_once"
                 or "allow" in str(o.get("optionId", "")).lower()),
                options[0] if options else {},
            )
            self._send_response(
                msg["id"],
                {"outcome": {"outcome": "selected", "optionId": choice.get("optionId")}},
            )
        else:
            # Unknown reverse-request: reply with an empty result to stay live.
            self._send_response(msg["id"], {})

    @staticmethod
    def _absorb_update(params: dict, pending: _Pending) -> None:
        """Accumulate one streamed `session/update` notification into `pending`."""
        update = params.get("update", {}) or {}
        kind = update.get("sessionUpdate")
        if kind == "agent_message_chunk":
            # The user-facing answer arrives as a stream of these text deltas.
            pending.chunks.append((update.get("content") or {}).get("text", ""))
        elif kind == "agent_thought_chunk":
            # Reasoning/thoughts — useful to trace, not part of the answer.
            pending.thoughts.append((update.get("content") or {}).get("text", ""))
        elif kind in ("tool_call", "tool_call_update"):
            # Observe copilot's tool loop (spec §3.2) for tracing.
            pending.tool_events.append({"update": kind, "data": update})

    def ask(self, prompt: str, *, timeout: float = 120.0) -> str:
        """Send one prompt on the persistent session and return assembled text.

        This is the ACP analogue of copilot_oneshot.ask(): same contract (str in,
        str out) but the session remembers prior turns. Raises ACPError on
        timeout or if the turn ends with no text (lets the facade fall back).
        """
        if self._proc is None:
            self.start()
        pending = _Pending()
        rid = self._send_request(
            "session/prompt",
            {
                "sessionId": self._session_id,
                # ACP prompt is a list of typed content blocks; we send one text.
                "prompt": [{"type": "text", "text": prompt}],
            },
        )
        resp = self._await_response(rid, timeout=timeout, pending=pending)
        if resp is None:
            raise ACPError(f"session/prompt timed out after {timeout}s")
        if "error" in resp:
            raise ACPError(f"session/prompt error: {json.dumps(resp['error'])[:200]}")
        pending.stop_reason = (resp.get("result") or {}).get("stopReason")
        text = "".join(pending.chunks).strip()
        if not text:
            raise ACPError("ACP turn produced no text")
        return text

    # -- lifecycle -------------------------------------------------------------

    def close(self) -> None:
        """Terminate the copilot subprocess. Safe to call more than once."""
        if self._proc is not None:
            try:
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None

    def __enter__(self) -> "CopilotACP":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def ask(prompt: str, *, timeout: float = 120.0) -> str:
    """One-shot convenience over a throwaway ACP session.

    WHY this exists alongside the class: the facade's default path wants "give me
    text for this prompt" without managing a session object. Agent folders that
    need persistence construct CopilotACP directly instead.
    """
    client = CopilotACP()
    try:
        client.start()
        return client.ask(prompt, timeout=timeout)
    finally:
        client.close()


if __name__ == "__main__":
    # Smoke test: prove the full ACP turn works end to end.
    # Run: uv run python 00_shared/copilot_acp.py
    print("[copilot_acp] opening session and asking for a PONG...")
    with CopilotACP() as c:
        print("[copilot_acp] answer:", repr(c.ask("Reply with exactly the word: PONG")))
