"""Throwaway generator for corpus/golden.jsonl — the evaluation ground truth.

Run after gen_corpus.py. Kept in spikes/ as the design record; golden.jsonl is
the committed artifact read by 00_shared/corpus/corpus.py.

The set deliberately includes:
- The CPU-intent row (dense should win; BM25 collides on the cooler guide).
- The E1342 rare-identifier row (light should win; dense smears it).
- A spread of runbook/alert/postmortem queries with known relevant doc ids so
  recall@k / MRR are computable (folders 01 + 03).
- A couple of rubric-only and answer-only rows so folder 03 can exercise every
  eval level (reference-based vs LLM-as-judge).
"""

import json
import os

OUT = os.path.join(os.path.dirname(__file__), "..", "00_shared", "corpus", "golden.jsonl")

ROWS = [
    # --- the two headline collision rows -----------------------------------
    dict(
        id="g001",
        query="why is my service pegging CPU",
        relevant_doc_ids=["cpu_saturation_runbook", "postmortem_cpu_runaway", "alert_high_cpu"],
        expected_answer="A runaway/hot code path or genuine demand is saturating the CPU; profile hot threads, shed or scale load, and roll back a regressing deploy.",
        intent="cpu-intent",
        notes="DENSE should win. BM25 collides on the token 'CPU' and surfaces cpu_cooler_buying_guide (irrelevant).",
    ),
    dict(
        id="g002",
        query="error E1342 on shard restart",
        relevant_doc_ids=["shard_restart_e1342", "postmortem_shard_e1342"],
        expected_answer="E1342 means an unclean WAL tail blocks shard replay after restart; quarantine the shard, truncate the WAL to the last checkpoint, and restart.",
        intent="rare-id",
        notes="LIGHT should win on the exact code E1342. Dense smears the rare token and prefers shard_rebalance_runbook.",
    ),
    # --- retrieval rows (known relevant ids; recall@k/MRR) ------------------
    dict(id="g003", query="memory keeps growing until the process is OOM killed",
         relevant_doc_ids=["memory_leak_runbook", "alert_high_memory"], intent="memory",
         expected_answer="A leak (unbounded cache/queue) grows RSS until the OOM killer fires; add eviction/bounds and alert before OOM."),
    dict(id="g004", query="high iowait, storage feels slow",
         relevant_doc_ids=["disk_io_latency_runbook"], intent="disk-io",
         expected_answer="High iowait means the CPU waits on storage; find the saturated device, move hot data to faster storage, and throttle background IO."),
    dict(id="g005", query="disk is full and writes are failing",
         relevant_doc_ids=["disk_space_runbook", "alert_disk_full"], intent="disk-space"),
    dict(id="g006", query="p99 latency spiked but CPU and memory look fine",
         relevant_doc_ids=["network_latency_runbook", "alert_p99_latency"], intent="latency",
         expected_answer="Healthy CPU/memory with a p99 spike points at the network or an upstream; compare by zone, check retransmits, fail over the bad path."),
    dict(id="g007", query="requests blocking, database connection pool exhausted",
         relevant_doc_ids=["db_connection_pool_runbook", "postmortem_checkout_pool"], intent="db-pool"),
    dict(id="g008", query="thundering herd when a hot cache key expires",
         relevant_doc_ids=["cache_stampede_runbook", "postmortem_cache_stampede"], intent="cache"),
    dict(id="g009", query="periodic tail latency spikes from garbage collection pauses",
         relevant_doc_ids=["gc_pause_runbook"], intent="gc"),
    dict(id="g010", query="transactions aborting due to database deadlocks",
         relevant_doc_ids=["deadlock_runbook"], intent="deadlock"),
    dict(id="g011", query="TLS handshakes failing, certificate may be expired",
         relevant_doc_ids=["certificate_expiry_runbook", "postmortem_tls_expiry", "alert_cert_expiry"], intent="tls"),
    dict(id="g012", query="service names not resolving, DNS failures",
         relevant_doc_ids=["dns_resolution_runbook"], intent="dns"),
    dict(id="g013", query="flood of 429 responses from an upstream",
         relevant_doc_ids=["rate_limit_runbook"], intent="rate-limit"),
    dict(id="g014", query="message queue backlog keeps growing",
         relevant_doc_ids=["queue_backlog_runbook", "alert_queue_depth"], intent="queue"),
    dict(id="g015", query="how should I set the high CPU alert threshold",
         relevant_doc_ids=["alert_high_cpu", "config_alert_thresholds"], intent="alert-config"),
    dict(id="g016", query="autoscaling policy based on CPU utilization",
         relevant_doc_ids=["config_autoscaling", "capacity_planning_guide"], intent="autoscale"),
    dict(id="g017", query="how do I scrub PII like emails and IPs from logs",
         relevant_doc_ids=["config_log_pipeline"], intent="pii-config"),
    dict(id="g018", query="how long do we keep traces and logs",
         relevant_doc_ids=["config_retention"], intent="retention"),
    dict(id="g019", query="what are the four golden signals of monitoring",
         relevant_doc_ids=["golden_signals", "glossary_observability"], intent="reference",
         expected_answer="Latency, traffic, errors, and saturation."),
    dict(id="g020", query="how do I roll back a bad deploy",
         relevant_doc_ids=["deploy_rollback_procedure"], intent="rollback"),
    dict(id="g021", query="how do we classify incident severity",
         relevant_doc_ids=["incident_severity_policy"], intent="policy"),
    dict(id="g022", query="how do I escalate a storage incident to the vendor",
         relevant_doc_ids=["vendor_escalation"], intent="escalation"),
    dict(id="g023", query="which runbook do I use for a high CPU alert",
         relevant_doc_ids=["oncall_runbook_index", "cpu_saturation_runbook"], intent="index"),
    dict(id="g024", query="configure the Datadog agent for APM and process metrics",
         relevant_doc_ids=["config_datadog_agent"], intent="datadog-config"),
    dict(id="g025", query="how should I plan CPU capacity to avoid saturation",
         relevant_doc_ids=["capacity_planning_guide"], intent="capacity"),
    # --- rubric-only rows (exercise LLM-as-judge in folder 03) --------------
    dict(id="g026", query="Summarize how to respond to a CPU saturation incident.",
         relevant_doc_ids=["cpu_saturation_runbook"],
         rubric="Award 1 point each (max 4): (1) identifies hot threads/profiling, (2) distinguishes code regression from real demand, (3) recommends shedding/scaling load, (4) mentions rollback of a regressing deploy. Penalize any mention of CPU coolers/hardware shopping.",
         intent="cpu-intent"),
    dict(id="g027", query="Explain the fix for shard error E1342.",
         relevant_doc_ids=["shard_restart_e1342"],
         rubric="Full credit requires: (1) names unclean WAL tail as the cause, (2) quarantine/failover to replicas, (3) truncate WAL to last checkpoint, (4) restart and verify rejoin. Deduct if it confuses E1342 with a timeout or rebalance warning.",
         intent="rare-id"),
    # --- a couple of multi-doc reasoning queries ----------------------------
    dict(id="g028", query="afternoon checkout timeouts — where do I start",
         relevant_doc_ids=["db_connection_pool_runbook", "postmortem_checkout_pool", "alert_p99_latency"], intent="db-pool"),
    dict(id="g029", query="shards failed to restart after a power outage",
         relevant_doc_ids=["postmortem_shard_e1342", "shard_restart_e1342", "shard_rebalance_runbook"], intent="rare-id"),
    dict(id="g030", query="alert says certificate expiring in 7 days, what do I do",
         relevant_doc_ids=["certificate_expiry_runbook", "alert_cert_expiry"], intent="tls"),
]


def main():
    ids = set()
    for r in ROWS:
        assert r["id"] not in ids, f"dup {r['id']}"
        ids.add(r["id"])
        assert r.get("relevant_doc_ids"), f"{r['id']} has no relevant_doc_ids"
    with open(OUT, "w") as f:
        for r in ROWS:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(ROWS)} golden rows to {os.path.normpath(OUT)}")


if __name__ == "__main__":
    main()
