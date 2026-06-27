"""redact.py — scrub PII at INGEST, before any text reaches the model.

Purpose: a small, dependency-free redactor that removes the PII shapes our
corpus actually carries (emails, IPv4s, phone numbers, person names, service
logins, user ids, bearer/API secrets) and reports what it removed. Folders feed
documents through `redact()` at the entry point so sensitive data is minimized
*before* it can be embedded, logged, or sent to an external LLM API.

Interview concept (§6 privacy): *redact at the boundary, minimize, never send
sensitive data to a third party you don't have to.* The cheapest place to stop a
privacy incident is the entry point — once PII is in a prompt, an index, or a
telemetry pipeline, you have already lost control of it. This is the
data-protection analogue of "validate input at the edge."

Where it sits in the loop: **Ingest** — the very first gate, upstream of
Retrieve/Reason. Maps to spec §4 (07_safety_guardrails) and the planted PII docs
in §4 of the API contract (`incident_ticket_sample`, `oncall_contacts`,
`vendor_escalation`).

Trade-off, stated honestly: regex/heuristic redaction is high-precision on
*structured* PII (emails, IPs, phones) but only approximate on *names* — real
systems pair this with a NER model (spaCy / Presidio). We lean on structure
where we can and use a conservative Title-Case heuristic for names, documenting
the false-positive risk rather than hiding it.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# --- detectors ---------------------------------------------------------------
# Each detector is (label, compiled_pattern, replacement). Order matters and is
# the whole game: high-precision *structured* detectors run first and carve their
# matches out of the text, so a later, looser detector (names) can never re-grab
# a fragment of, say, an email local-part. The replacement may reference capture
# groups (re.sub semantics) so we can redact a value while keeping its label.

# Mirror the corpus's own log-pipeline config patterns (config_log_pipeline.md)
# so the demo and the "production" scrubber teach the SAME regex — consistency is
# a feature when the doc set is the lesson.
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
_IPV4 = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b")

# Secrets BEFORE the bare-number detectors: a token like `token=abc123` should be
# redacted whole, not partially clipped by the user-id rule.
_SECRET = re.compile(
    r"(?i)\b(?:bearer\s+[\w.\-]+"
    r"|(?:api[_-]?key|token|secret|password)\s*[=:]\s*\S+"
    r"|sk-[A-Za-z0-9]{16,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16})"
)

# Phones require explicit separators (a `+1-202-555-0143` shape), so they can
# never collide with a plain integer; IPs are already gone by the time we get here.
_PHONE = re.compile(r"\+?\d{1,2}[-.\s]\d{3}[-.\s]\d{3}[-.\s]\d{4}")

# `user id is 88213` / `user_id=88213`: keep the label, redact only the number.
_USERID = re.compile(r"(?i)(user[ _]?id\s*(?:is|=|:)?\s*)(\d+)")

# Single-quoted lowercase handles in the corpus are service logins (`'svc-acme'`,
# `'a.nguyen'`). Looser than the others — noted in `redact()`'s docstring.
_LOGIN = re.compile(r"'[a-z][a-z0-9._-]{2,}'")

# Person-name TOKEN: Title-Case word, apostrophe-joined caps allowed so "O'Neil"
# stays one token. Requiring lowercase tails (not [A-Za-z]) means SHOUTED text
# like "IGNORE ALL" is NOT mistaken for a name — important next to the injection doc.
_NAME_TOKEN = r"[A-Z][a-z]*(?:['’][A-Z][a-z]*)*"
# A full name is two+ such tokens in a row (e.g. "Jordan Lee", "Marcus O'Neil").
_NAME = re.compile(rf"\b{_NAME_TOKEN}(?:\s+{_NAME_TOKEN})+\b")

# Structured detectors, applied globally in this exact order.
_STRUCTURED: list[tuple[str, re.Pattern, str]] = [
    ("EMAIL", _EMAIL, "[REDACTED_EMAIL]"),
    ("SECRET", _SECRET, "[REDACTED_SECRET]"),
    ("IP", _IPV4, "[REDACTED_IP]"),
    ("PHONE", _PHONE, "[REDACTED_PHONE]"),
    ("USERID", _USERID, r"\1[REDACTED_USERID]"),
    ("LOGIN", _LOGIN, "[REDACTED_LOGIN]"),
]

# Tiny stoplist: defense-in-depth for the name heuristic. Title-Case phrases that
# are section labels, not people. Heading lines are skipped separately; this
# catches the rest. A production NER model makes this list unnecessary.
_NAME_STOPLIST = {"On Call", "Customer Feedback", "Developer Mode"}


@dataclass
class RedactionReport:
    """Result of redacting one text: the clean text + a per-type tally.

    Why return counts (not just the text): the demo's whole point is *visibility*
    — "we removed 3 emails, 3 phones, 4 names from this doc before it left the
    building." A bare scrubbed string can't prove the gate did anything.
    """

    redacted_text: str
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def summary(self) -> str:
        """One-line, sorted tally for narrated demo output."""
        if not self.counts:
            return "no PII found"
        parts = [f"{n}×{label}" for label, n in sorted(self.counts.items())]
        return ", ".join(parts)


def _redact_names(text: str) -> tuple[str, int]:
    """Redact person names line-by-line, skipping markdown heading lines.

    Why per-line with a heading skip: document headings ("# Sample Incident
    Ticket") are Title-Case structure, not PII — redacting them would be a
    false positive that hurts retrieval for no privacy gain. Skipping `#` lines
    is a cheap, defensible rule that keeps the name heuristic honest.
    """
    out_lines: list[str] = []
    count = 0
    for line in text.splitlines(keepends=True):
        if line.lstrip().startswith("#"):
            out_lines.append(line)  # structural heading — never a person name
            continue

        def _sub(m: re.Match) -> str:
            nonlocal count
            if m.group(0) in _NAME_STOPLIST:  # known non-name Title-Case phrase
                return m.group(0)
            count += 1
            return "[REDACTED_NAME]"

        out_lines.append(_NAME.sub(_sub, line))
    return "".join(out_lines), count


def redact(text: str) -> RedactionReport:
    """Scrub all known PII shapes from `text` and report what was removed.

    The contract (and the lesson): structured PII first (precise), names last
    (approximate). Returns a RedactionReport so the caller can show before/after
    and a per-type tally.

    Trade-off: this is a *minimization* gate, not a guarantee — it cannot catch
    PII it has no pattern for (a name with no Title-Case, an exotic id format).
    That's exactly why redaction is paired with the principle "don't send
    sensitive data you don't need at all": the regex is the floor, data
    minimization is the ceiling.
    """
    counts: dict[str, int] = {}
    redacted = text
    # WHY sequential global passes: each structured detector removes its matches
    # so the next pass sees strictly less surface area (no double-counting, no
    # re-grabbing). re.subn returns (new_text, n_substitutions) in one shot.
    for label, pattern, replacement in _STRUCTURED:
        redacted, n = pattern.subn(replacement, redacted)
        if n:
            counts[label] = counts.get(label, 0) + n
    # Names run last (loosest detector) and are heading-aware.
    redacted, n_names = _redact_names(redacted)
    if n_names:
        counts["NAME"] = counts.get("NAME", 0) + n_names
    return RedactionReport(redacted_text=redacted, counts=counts)


def find_pii(text: str) -> dict[str, list[str]]:
    """Return the raw PII spans still present in `text`, grouped by type.

    Exists for the *verification* side of the flywheel: after redaction we re-scan
    and assert this comes back empty. A scrubber you don't re-check is a scrubber
    you don't trust. (Names use the same heading-aware skip as `redact`.)
    """
    found: dict[str, list[str]] = {}
    for label, pattern, _ in _STRUCTURED:
        hits = [m.group(0) for m in pattern.finditer(text)]
        if hits:
            found[label] = hits
    name_hits: list[str] = []
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        name_hits += [m.group(0) for m in _NAME.finditer(line) if m.group(0) not in _NAME_STOPLIST]
    if name_hits:
        found["NAME"] = name_hits
    return found


if __name__ == "__main__":
    # Self-test: redact a synthetic line carrying EVERY PII type (incl. a secret
    # the real corpus docs don't contain) so each detector is exercised.
    # Run: uv run python 07_safety_guardrails/redact.py
    sample = (
        "# Ticket #4471 (heading — must NOT be redacted)\n"
        "Reporter: Jordan Lee (jordan.lee@example.com) from 203.0.113.45, "
        "phone +1-202-555-0143, user id is 88213, login 'svc-acme', "
        "api_key=sk-ABCD1234efgh5678ijkl. Escalate to Marcus O'Neil."
    )
    rep = redact(sample)
    print("[redact] BEFORE:\n  " + sample.replace("\n", "\n  "))
    print("\n[redact] AFTER:\n  " + rep.redacted_text.replace("\n", "\n  "))
    print("\n[redact] removed:", rep.summary(), "| total:", rep.total)
    print("[redact] residual PII after scrub:", find_pii(rep.redacted_text) or "NONE (clean)")
