"""
Example 6: Claude Code Conversation Behavior Analysis (with Latency)
=====================================================================
Learn: Parse Claude Code JSONL logs → reconstruct as Langfuse traces
       with latency tracking: thinking time, tool execution time, turn time.

Run:  uv run python examples/06_claude_code_analysis.py
Then: Open http://localhost:3100 → Traces / Model Latencies to explore.
"""

import json
import sys
from pathlib import Path
from datetime import datetime
from collections import Counter

from shared import get_langfuse

lf = get_langfuse()


def _parse_ts(ts: str | None) -> datetime | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except Exception:
        return None


def _diff_sec(t1: str | None, t2: str | None) -> float | None:
    d1, d2 = _parse_ts(t1), _parse_ts(t2)
    if d1 and d2:
        diff = (d2 - d1).total_seconds()
        return diff if 0 <= diff < 3600 else None  # cap at 1h to filter bad data
    return None


# ── Parse Claude Code JSONL ──────────────────────────────────────────

def parse_conversation(jsonl_path: str) -> dict:
    messages = []
    session_id = None
    project = Path(jsonl_path).parent.name

    with open(jsonl_path) as f:
        for line in f:
            obj = json.loads(line.strip())
            msg_type = obj.get("type", obj.get("role", "unknown"))

            if msg_type == "permission-mode":
                session_id = obj.get("sessionId")
                continue
            if msg_type in ("last-prompt", "file-history-snapshot"):
                continue
            if msg_type in ("user", "assistant", "attachment"):
                messages.append(obj)

    return {
        "session_id": session_id or Path(jsonl_path).stem,
        "project": project.replace("-Users-tingzhen-Projects-", ""),
        "messages": messages,
        "path": jsonl_path,
    }


def extract_turns(messages: list) -> list[dict]:
    turns = []
    for msg in messages:
        role = msg.get("role") or msg.get("type")
        timestamp = msg.get("timestamp")

        if role == "user":
            content = msg.get("message", {})
            if isinstance(content, dict):
                blocks = content.get("content", [])
                if isinstance(blocks, list):
                    for block in blocks:
                        if isinstance(block, dict) and block.get("type") == "tool_result":
                            turns.append({
                                "type": "tool_result",
                                "tool_use_id": block.get("tool_use_id"),
                                "content": str(block.get("content", ""))[:500],
                                "timestamp": timestamp,
                            })
                        elif isinstance(block, dict) and block.get("type") == "text":
                            turns.append({
                                "type": "user_message",
                                "text": block.get("text", "")[:500],
                                "timestamp": timestamp,
                            })
                elif isinstance(content, str):
                    turns.append({
                        "type": "user_message",
                        "text": content[:500],
                        "timestamp": timestamp,
                    })

        elif role == "assistant":
            msg_content = msg.get("message", {})
            content = msg_content.get("content", [])
            model = msg_content.get("model", "unknown")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict):
                        if block.get("type") == "tool_use":
                            turns.append({
                                "type": "tool_use",
                                "tool_name": block.get("name"),
                                "tool_use_id": block.get("id"),
                                "input_preview": json.dumps(block.get("input", {}), ensure_ascii=False)[:300],
                                "model": model,
                                "timestamp": timestamp,
                            })
                        elif block.get("type") == "text":
                            text = block.get("text", "")
                            if text.strip():
                                turns.append({
                                    "type": "assistant_text",
                                    "text": text[:500],
                                    "model": model,
                                    "timestamp": timestamp,
                                })
    return turns


# ── Compute latencies ────────────────────────────────────────────────

def compute_latencies(turns: list) -> dict:
    """Compute three types of latency from conversation turns."""

    # 1. Thinking latency: user_message → first assistant response
    thinking_latencies = []
    for i, t in enumerate(turns):
        if t["type"] == "user_message":
            for j in range(i + 1, min(i + 50, len(turns))):
                if turns[j]["type"] in ("tool_use", "assistant_text"):
                    diff = _diff_sec(t["timestamp"], turns[j]["timestamp"])
                    if diff is not None:
                        thinking_latencies.append(diff)
                    break

    # 2. Tool execution latency: tool_use → matching tool_result
    tool_latencies = {}  # tool_name → list of latencies
    tool_use_map = {}    # tool_use_id → (tool_name, timestamp)
    for t in turns:
        if t["type"] == "tool_use" and t.get("tool_use_id"):
            tool_use_map[t["tool_use_id"]] = (t["tool_name"], t["timestamp"])
        elif t["type"] == "tool_result" and t.get("tool_use_id"):
            if t["tool_use_id"] in tool_use_map:
                name, start_ts = tool_use_map[t["tool_use_id"]]
                diff = _diff_sec(start_ts, t["timestamp"])
                if diff is not None:
                    tool_latencies.setdefault(name, []).append(diff)

    # 3. Turn latency: user_message → next user_message (full round-trip)
    turn_latencies = []
    user_indices = [i for i, t in enumerate(turns) if t["type"] == "user_message"]
    for k in range(len(user_indices) - 1):
        diff = _diff_sec(turns[user_indices[k]]["timestamp"], turns[user_indices[k + 1]]["timestamp"])
        if diff is not None:
            turn_latencies.append(diff)

    # Aggregate
    def _stats(vals):
        if not vals:
            return None
        vals = sorted(vals)
        return {
            "count": len(vals),
            "avg": round(sum(vals) / len(vals), 2),
            "p50": round(vals[len(vals) // 2], 2),
            "p90": round(vals[int(len(vals) * 0.9)], 2),
            "min": round(vals[0], 2),
            "max": round(vals[-1], 2),
        }

    tool_latency_stats = {}
    for name, vals in sorted(tool_latencies.items(), key=lambda x: -len(x[1])):
        tool_latency_stats[name] = _stats(vals)

    return {
        "thinking": _stats(thinking_latencies),
        "turn": _stats(turn_latencies),
        "tool": tool_latency_stats,
    }


def compute_stats(turns: list) -> dict:
    tool_calls = [t for t in turns if t["type"] == "tool_use"]
    user_msgs = [t for t in turns if t["type"] == "user_message"]
    tool_counter = Counter(t["tool_name"] for t in tool_calls)

    timestamps = [t["timestamp"] for t in turns if t.get("timestamp")]
    duration_sec = None
    if len(timestamps) >= 2:
        duration_sec = _diff_sec(timestamps[0], timestamps[-1])

    latencies = compute_latencies(turns)

    return {
        "total_turns": len(turns),
        "user_messages": len(user_msgs),
        "tool_calls": len(tool_calls),
        "tool_breakdown": dict(tool_counter.most_common(20)),
        "models_used": list(set(t.get("model") for t in tool_calls if t.get("model"))),
        "duration_seconds": duration_sec,
        "tools_per_user_msg": round(len(tool_calls) / max(len(user_msgs), 1), 1),
        "latencies": latencies,
    }


# ── Push to Langfuse ────────────────────────────────────────────────

def push_to_langfuse(conv: dict, turns: list, stats: dict):
    with lf.start_as_current_observation(
        as_type="span",
        name="claude-code-session",
        input={"project": conv["project"], "session_id": conv["session_id"]},
    ) as root:
        root.update(
            output=stats,
            metadata={
                "project": conv["project"],
                "session_id": conv["session_id"],
                "source": "claude-code-jsonl",
                "file": conv["path"],
            },
        )

        # Scores: basic stats
        lf.score_current_trace(name="total_tool_calls", value=stats["tool_calls"])
        lf.score_current_trace(name="tools_per_user_msg", value=stats["tools_per_user_msg"])
        if stats["duration_seconds"]:
            lf.score_current_trace(name="duration_minutes", value=round(stats["duration_seconds"] / 60, 1))

        # Scores: latencies
        lat = stats["latencies"]
        if lat["thinking"]:
            lf.score_current_trace(name="thinking_latency_p50", value=lat["thinking"]["p50"])
            lf.score_current_trace(name="thinking_latency_p90", value=lat["thinking"]["p90"])
        if lat["turn"]:
            lf.score_current_trace(name="turn_latency_p50", value=lat["turn"]["p50"])

        # Child spans for each user turn
        current_user_msg = None
        tool_batch = []

        for turn in turns:
            if turn["type"] == "user_message":
                if current_user_msg and tool_batch:
                    _create_turn_span(current_user_msg, tool_batch)
                current_user_msg = turn
                tool_batch = []
            elif turn["type"] in ("tool_use", "tool_result"):
                tool_batch.append(turn)

        if current_user_msg and tool_batch:
            _create_turn_span(current_user_msg, tool_batch)


def _create_turn_span(user_msg: dict, tools: list):
    # Calculate turn latency
    tool_uses = [t for t in tools if t["type"] == "tool_use"]
    tool_results = [t for t in tools if t["type"] == "tool_result"]

    first_response_ts = tool_uses[0]["timestamp"] if tool_uses else None
    thinking_time = _diff_sec(user_msg["timestamp"], first_response_ts)

    with lf.start_as_current_observation(
        as_type="span",
        name=f"turn: {user_msg['text'][:60]}",
        input=user_msg["text"],
    ) as turn_span:
        tool_names = [t["tool_name"] for t in tool_uses]
        turn_span.update(
            output={"tool_count": len(tool_uses), "tools": tool_names},
            metadata={
                "tool_sequence": tool_names,
                "thinking_time_sec": thinking_time,
            },
        )

        # Build tool_use_id → tool_result lookup
        result_map = {}
        for tr in tool_results:
            if tr.get("tool_use_id"):
                result_map[tr["tool_use_id"]] = tr

        # Create generation spans for each tool call (with latency)
        for tool in tool_uses:
            result = result_map.get(tool.get("tool_use_id"))
            tool_latency = _diff_sec(tool["timestamp"], result["timestamp"]) if result else None

            with lf.start_as_current_observation(
                as_type="generation",
                name=f"{tool['tool_name']}",
                model=tool.get("model", "claude-code"),
                input=tool["input_preview"],
            ) as tool_span:
                tool_span.update(
                    output=result["content"][:500] if result else None,
                    metadata={
                        "tool_name": tool["tool_name"],
                        "latency_sec": tool_latency,
                        "timestamp": tool.get("timestamp"),
                    },
                )


# ── Main ─────────────────────────────────────────────────────────────

def analyze_file(jsonl_path: str):
    print(f"\n📂 Analyzing: {jsonl_path}")

    conv = parse_conversation(jsonl_path)
    turns = extract_turns(conv["messages"])
    stats = compute_stats(turns)

    print(f"   Project: {conv['project']}")
    print(f"   Session: {conv['session_id'][:8]}...")
    print(f"   User messages: {stats['user_messages']}")
    print(f"   Tool calls: {stats['tool_calls']}")
    print(f"   Tools/user msg: {stats['tools_per_user_msg']}")
    if stats["duration_seconds"]:
        print(f"   Duration: {stats['duration_seconds']/60:.1f} min")

    lat = stats["latencies"]
    if lat["thinking"]:
        print(f"   ⏱  Thinking latency: p50={lat['thinking']['p50']}s  p90={lat['thinking']['p90']}s  avg={lat['thinking']['avg']}s")
    if lat["turn"]:
        print(f"   ⏱  Turn latency:     p50={lat['turn']['p50']}s  p90={lat['turn']['p90']}s")
    if lat["tool"]:
        print(f"   ⏱  Tool latencies (avg):")
        for name, s in list(lat["tool"].items())[:5]:
            print(f"       {name}: {s['avg']}s (n={s['count']})")

    print(f"   Top tools: {list(stats['tool_breakdown'].items())[:5]}")

    push_to_langfuse(conv, turns, stats)
    print(f"   ✓ Pushed to Langfuse")

    return stats


if __name__ == "__main__":
    if len(sys.argv) > 1:
        files = sys.argv[1:]
    else:
        base = Path.home() / ".claude" / "projects"
        all_files = sorted(base.rglob("*.jsonl"), key=lambda p: p.stat().st_size, reverse=True)
        files = [str(f) for f in all_files[:5]]
        print(f"Auto-discovered {len(all_files)} conversations, analyzing top 5 by size:\n")

    all_stats = []
    for f in files:
        try:
            stats = analyze_file(f)
            all_stats.append(stats)
        except Exception as e:
            print(f"   ✗ Error: {e}")

    if all_stats:
        print("\n" + "=" * 60)
        print("📊 AGGREGATE SUMMARY")
        print("=" * 60)
        total_tools = sum(s["tool_calls"] for s in all_stats)
        total_user = sum(s["user_messages"] for s in all_stats)

        merged = Counter()
        for s in all_stats:
            merged.update(s["tool_breakdown"])

        print(f"   Sessions analyzed: {len(all_stats)}")
        print(f"   Total user messages: {total_user}")
        print(f"   Total tool calls: {total_tools}")
        print(f"   Avg tools/user msg: {total_tools / max(total_user, 1):.1f}")

        # Aggregate latencies
        all_thinking = [s["latencies"]["thinking"] for s in all_stats if s["latencies"]["thinking"]]
        if all_thinking:
            avg_p50 = sum(t["p50"] for t in all_thinking) / len(all_thinking)
            avg_p90 = sum(t["p90"] for t in all_thinking) / len(all_thinking)
            print(f"\n   ⏱  Avg thinking latency: p50={avg_p50:.1f}s  p90={avg_p90:.1f}s")

        print(f"\n   Top tools overall:")
        for tool, count in merged.most_common(10):
            print(f"     {tool}: {count}")

    lf.flush()
    print(f"\n✓ Check Langfuse UI → Traces & Model Latencies")
