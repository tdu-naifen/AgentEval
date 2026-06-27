"""Throwaway spike: prove a FULL copilot --acp turn from Python.

Goal: initialize -> session/new -> session/prompt -> consume session/update
notifications until the prompt result arrives -> assemble streamed text.
Discover exact method names / streaming-end signal empirically.
"""
import json
import os
import queue
import subprocess
import sys
import threading
import time

REPO = "/Users/tingzhen/Projects/AgentEval"


def load_token() -> str:
    p = os.path.expanduser("~/.config/github-copilot/apps.json")
    with open(p) as f:
        d = json.load(f)
    return next(iter(d.values()))["oauth_token"]


def main():
    env = dict(os.environ)
    tok = load_token()
    env["COPILOT_GITHUB_TOKEN"] = tok
    env["GITHUB_TOKEN"] = tok

    proc = subprocess.Popen(
        ["copilot", "--acp"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        bufsize=1,
    )

    inbox: "queue.Queue[dict]" = queue.Queue()

    def reader():
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                inbox.put(json.loads(line))
            except Exception:
                inbox.put({"_raw": line})

    threading.Thread(target=reader, daemon=True).start()

    _id = [0]

    def send(method, params):
        _id[0] += 1
        msg = {"jsonrpc": "2.0", "id": _id[0], "method": method, "params": params}
        proc.stdin.write(json.dumps(msg) + "\n")
        proc.stdin.flush()
        return _id[0]

    def send_result(req_id, result):
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": result}) + "\n")
        proc.stdin.flush()

    def wait_for_id(want_id, timeout=60):
        """Return the response with id==want_id; auto-answer agent->client requests meanwhile."""
        chunks = []
        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                msg = inbox.get(timeout=deadline - time.time())
            except queue.Empty:
                break
            # Response to our request?
            if msg.get("id") == want_id and ("result" in msg or "error" in msg):
                return msg, chunks
            # Agent -> client request (needs a response)
            if "method" in msg and "id" in msg:
                m = msg["method"]
                print(f"  <- agent REQUEST {m} id={msg['id']} params={json.dumps(msg.get('params'))[:200]}")
                if m == "session/request_permission":
                    opts = msg["params"].get("options", [])
                    allow = next((o for o in opts if "allow" in o.get("optionId", "").lower() or o.get("kind") == "allow_once"), opts[0] if opts else {})
                    send_result(msg["id"], {"outcome": {"outcome": "selected", "optionId": allow.get("optionId")}})
                else:
                    # Unknown request: reply with empty result to keep the turn moving.
                    send_result(msg["id"], {})
                continue
            # Notification
            if msg.get("method") == "session/update":
                upd = msg["params"].get("update", {})
                kind = upd.get("sessionUpdate")
                if kind in ("agent_message_chunk", "agent_thought_chunk"):
                    txt = upd.get("content", {}).get("text", "")
                    chunks.append((kind, txt))
                    print(f"  <- update {kind}: {txt[:80]!r}")
                else:
                    print(f"  <- update {kind}: {json.dumps(upd)[:160]}")
                continue
            print(f"  <- other: {json.dumps(msg)[:200]}")
        return None, chunks

    try:
        print("== initialize ==")
        rid = send("initialize", {"protocolVersion": 1, "clientCapabilities": {"fs": {"readTextFile": False, "writeTextFile": False}}})
        resp, _ = wait_for_id(rid, 15)
        print("  initialize result keys:", list((resp or {}).get("result", {}).keys()))

        print("== session/new ==")
        rid = send("session/new", {"cwd": REPO, "mcpServers": []})
        resp, _ = wait_for_id(rid, 20)
        if resp and "error" in resp:
            print("  session/new ERROR:", json.dumps(resp["error"])[:300])
            # Maybe needs authenticate first
            print("== authenticate (copilot-login) ==")
            rid = send("authenticate", {"methodId": "copilot-login"})
            resp2, _ = wait_for_id(rid, 20)
            print("  authenticate ->", json.dumps(resp2)[:200] if resp2 else None)
            rid = send("session/new", {"cwd": REPO, "mcpServers": []})
            resp, _ = wait_for_id(rid, 20)
        sess = (resp or {}).get("result", {})
        session_id = sess.get("sessionId") or sess.get("session_id")
        print("  sessionId:", session_id)
        if not session_id:
            print("  FULL session/new resp:", json.dumps(resp)[:400])
            return

        print("== session/prompt ==")
        rid = send("session/prompt", {
            "sessionId": session_id,
            "prompt": [{"type": "text", "text": "Reply with exactly the word: PONG"}],
        })
        resp, chunks = wait_for_id(rid, 60)
        print("  prompt result:", json.dumps(resp)[:200] if resp else "TIMEOUT")
        text = "".join(t for k, t in chunks if k == "agent_message_chunk")
        print("  ASSEMBLED TEXT:", repr(text))
        print("  SPIKE_OK" if text.strip() else "  SPIKE_NO_TEXT")
    finally:
        try:
            proc.terminate()
        except Exception:
            pass


if __name__ == "__main__":
    main()
