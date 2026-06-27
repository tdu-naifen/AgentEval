"""06_pipeline_vs_agent — same task, two architectures, measured head-to-head.

This package solves ONE corpus question (the E1342 rare-id root-cause question)
twice — as a fixed Python pipeline and as an autonomous tool-driving agent — and
measures latency, cost, predictability, and quality to make the §4 "default to a
pipeline, upgrade to an agent only for dynamic next-step decisions" claim empirical.

Modules:
  common.py   — the shared task, the prebuilt index, the LLM-call meter, the grader
  pipeline.py — fixed steps: retrieve -> synthesize -> validate (1 LLM call)
  agent.py    — observed ask_json loop over CorpusTools (variable LLM calls)
  measure.py  — run each variant N times and aggregate the four dimensions
  run.py      — orchestrate, print the comparison table + data-backed conclusion

Folder name starts with a digit, so (like 00_shared) it is loaded under the clean
package alias `pva` by run.py before its submodules' relative imports resolve.

Maps to spec §4 (06_pipeline_vs_agent) and §7 (cost/latency/correctness trade-off).
"""
