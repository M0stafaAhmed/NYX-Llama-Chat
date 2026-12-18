"""Hash and provenance diagnostics. They report; they never gate an evaluation.

Every function here answers a question about a dataset or a checkpoint. None of
them raises on drift: a mismatch is a ``drift`` finding, a missing value is an
``unknown`` finding, and both travel into the report beside the result.
"""

from __future__ import annotations

import hashlib
import json
import re

from .model import Diagnostic

MATCH = "match"
DRIFT = "drift"
UNKNOWN = "unknown"


def canonical_text(value):
    """Remove serialization noise, keep content.

    Byte-order mark, line endings and trailing blank lines are representation.
    Leading indentation, runs of spaces, trailing spaces on a line and every word
    are content and stay.
    """

    text = value.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    return text.rstrip("\n")


def canonical_method(value):
    """A stable string for one method representation.

    A structured representation is re-serialized with sorted keys, so JSON
    formatting and key order cannot change the digest. A textual representation
    is normalized with :func:`canonical_text`.
    """

    if isinstance(value, (dict, list)):
        return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return canonical_text(str(value))


def method_label(value):
    if isinstance(value, dict):
        for key in ("title", "name", "label"):
            candidate = value.get(key)
            if isinstance(candidate, str) and candidate.strip():
                return canonical_text(candidate).strip()
        return ""
    for line in canonical_text(str(value)).split("\n"):
        if line.strip():
            return line.strip()
    return ""


def method_content_hashes(methods):
    """One digest per method, over its canonical representation."""

    return {
        method_id: hashlib.sha256(canonical_method(value).encode("utf-8")).hexdigest()
        for method_id, value in sorted(methods.items())
    }


def method_set_hash(methods):
    """A digest over the whole catalog: ids and labels, never bodies."""

    inventory = [[method_id, method_label(value)] for method_id, value in sorted(methods.items())]
    return hashlib.sha256(
        json.dumps(inventory, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    ).hexdigest()


def compare(recorded, computed):
    if not recorded or not computed:
        return UNKNOWN
    return MATCH if recorded == computed else DRIFT


def method_drift(recorded, computed):
    """Which methods were added, removed or changed between two digests."""

    recorded = recorded or {}
    computed = computed or {}
    added = sorted(set(computed) - set(recorded))
    removed = sorted(set(recorded) - set(computed))
    changed = sorted(
        method_id
        for method_id in set(recorded) & set(computed)
        if recorded[method_id] != computed[method_id]
    )
    return {"added": added, "removed": removed, "changed": changed}


def catalog_diagnostics(recorded_methods, recorded_set_hash, canonical_methods, canonical_set_hash):
    """Report catalog identity and drift without refusing anything."""

    findings = []
    if recorded_set_hash is None and recorded_methods is None:
        findings.append(
            Diagnostic(
                code="method_catalog_unknown",
                message="The artifact records no method catalog, so catalog identity is unknown.",
                detail={"status": UNKNOWN},
            )
        )
        return findings
    if canonical_set_hash is None:
        findings.append(
            Diagnostic(
                code="method_catalog_uncompared",
                message="No method catalog was supplied, so the recorded catalog was not compared.",
                detail={"status": UNKNOWN, "recorded_set_hash": recorded_set_hash},
            )
        )
        return findings
    status = compare(recorded_set_hash, canonical_set_hash)
    detail = {"status": status, "recorded": recorded_set_hash, "current": canonical_set_hash}
    if recorded_methods is not None:
        detail["methods"] = method_drift(recorded_methods, method_content_hashes(canonical_methods))
    if status == DRIFT:
        findings.append(
            Diagnostic(
                code="method_catalog_drift",
                message="The method catalog differs from the one this artifact records.",
                detail=detail,
            )
        )
    elif status == MATCH:
        findings.append(
            Diagnostic(
                code="method_catalog_match",
                message="The method catalog matches the one this artifact records.",
                severity="info",
                detail=detail,
            )
        )
    return findings


METHOD_IDENTIFIER = re.compile(r"\b(?:SUB-\d{3}-\d{2}|DOM-\d{3})\b")
