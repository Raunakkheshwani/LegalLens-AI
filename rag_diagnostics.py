"""Local, read-only observability helpers. No extra LLM or retrieval calls."""
from __future__ import annotations

import copy
import hashlib
import json
import os
from datetime import datetime, timezone
from functools import wraps
from time import perf_counter
from typing import Any

SCHEMA_VERSION = "legallens-diagnostics-v1"
BASE_COMMIT = "dc8d18a6948870b1e9dff130f95f6df76550e7ac"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def file_sha256(path: str) -> str | None:
    """Observe file identity without changing the existing cache/index."""
    try:
        digest = hashlib.sha256()
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()
    except OSError:
        return None


def chunk_record(doc: Any, rank: int, **extra: Any) -> dict:
    """Content key matches existing RRF deduplication; preserve exact text.

    Source paths are reduced to filenames; PDF page is 1-based when present.
    Identical text intentionally shares a key, just as in the original RRF.
    """
    content = doc.page_content
    meta = doc.metadata or {}
    page = meta.get("page")
    page_number = page + 1 if isinstance(page, int) and not isinstance(page, bool) else None
    return {
        "rank": rank,
        "chunk_id": hashlib.sha256(content.encode("utf-8")).hexdigest(),
        "source": os.path.basename(str(meta.get("source") or "").replace("\\", "/")),
        "page": page_number,
        "page_label": str(meta["page_label"]) if meta.get("page_label") is not None else None,
        "text": content,
        **extra,
    }


def instrument_node(name, node):
    """Attach diagnostics to graph updates without altering business fields.

    Each event measures node execution, not checkpoint I/O or human wait time.
    All captured state is JSON-compatible and survives SQLite checkpointing.
    """
    @wraps(node)
    def wrapped(state):
        start = perf_counter()
        update = dict(node(state))
        ms = round((perf_counter() - start) * 1000, 2)
        critique_meta = update.pop("_critique_meta", None)
        if name == "retrieve":
            # A new retrieval begins a new run even for a reused thread.
            diagnostics = copy.deepcopy(update.get("diagnostics", {}))
            diagnostics["events"] = []
        else:
            diagnostics = copy.deepcopy(state.get("diagnostics") or {})

        event = {"node": name, "duration_ms": ms, "at_utc": utc_now()}
        if name in ("draft", "revise"):
            event["answer"] = update.get("draft_answer", "")
            event["revision"] = update.get("loop_count", state.get("loop_count", 0))
            if "prompt_variant" in update or state.get("prompt_variant"):
                event["prompt_variant"] = update.get("prompt_variant") or state.get("prompt_variant")
        elif name == "critique":
            event["feedback"] = update.get("critique", "")
            event["needs_revision"] = bool(update.get("needs_revision"))
            event["revision"] = state.get("loop_count", 0)
            if isinstance(critique_meta, dict):
                event.update(critique_meta)
            else:
                for k in ("critic_variant", "parse_status", "verdict", "issues", "force_human_review"):
                    state_key = {
                        "parse_status": "critique_parse_status",
                        "verdict": "critique_verdict",
                        "issues": "critique_issues",
                    }.get(k, k)
                    if state_key in update:
                        event[k] = update[state_key]
        elif name == "human_review":
            event["reviewed_answer"] = state.get("draft_answer", "")
        elif name == "finalize":
            event["answer"] = update.get("final_answer", "")
        diagnostics.setdefault("events", []).append(event)
        return {**update, "diagnostics": diagnostics}
    return wrapped


def build_report(
    values: dict,
    thread_id: str,
    status: str,
    expected_document_id: str | None,
    uploaded_sha256: str | None,
    invoke_ms: float,
    previous: dict | None = None,
) -> dict:
    """Export a completed or paused run; NEVER imply pending drafts were approved."""
    trace = copy.deepcopy(values.get("diagnostics") or {})
    doc = trace.get("document", {})
    actual_id = values.get("document_id") or None
    before_sha = doc.get("file_sha256_before_retrieval")
    after_sha = doc.get("file_sha256_after_retrieval")
    warnings = []
    if expected_document_id and actual_id != expected_document_id:
        warnings.append("Indexed document ID differs from the document returned by retrieval.")
    if uploaded_sha256 and before_sha != uploaded_sha256:
        warnings.append("File bytes observed before retrieval differ from the uploaded file (or could not be read).")
    if uploaded_sha256 and after_sha != uploaded_sha256:
        warnings.append("File bytes observed after retrieval differ from the uploaded file (or could not be read).")
    if before_sha != after_sha:
        warnings.append("File identity changed during retrieval.")
    if not uploaded_sha256 or not before_sha or not after_sha:
        warnings.append("File identity could not be fully verified.")
    is_pending = status == "pending_review"
    events = trace.get("events", [])
    drafts = [event for event in events if event["node"] in ("draft", "revise")]
    timings = [dict(node=e["node"], duration_ms=e["duration_ms"]) for e in events]
    prior_invokes = (previous or {}).get("invoke_durations_ms", [])
    invoke_durations = [*prior_invokes, round(float(invoke_ms), 2)]
    return {
        "schema_version": SCHEMA_VERSION,
        "instrumented_base_commit": BASE_COMMIT,
        "run_id": thread_id,
        "captured_at_utc": utc_now(),
        "status": status,
        "query": values.get("query", ""),
        "document": {
            **doc,
            "expected_indexed_id": expected_document_id,
            "retrieved_document_id": actual_id,
            "uploaded_sha256": uploaded_sha256,
        },
        "configuration": trace.get("configuration", {}),
        "prompt_variant": values.get("prompt_variant") or trace.get("configuration", {}).get("prompt_variant"),
        "critic_variant": values.get("critic_variant") or trace.get("configuration", {}).get("critic_variant"),
        "critique_parse_status": values.get("critique_parse_status"),
        "critique_verdict": values.get("critique_verdict"),
        "critique_issues": list(values.get("critique_issues") or []),
        "force_human_review": bool(values.get("force_human_review")),
        "retrieval": trace.get("retrieval", {}),
        "retrieved_chunks": list(values.get("retrieved_chunks", [])),
        "initial_draft": drafts[0].get("answer") if drafts else None,
        "ai_answer_before_human_review": drafts[-1].get("answer") if drafts else None,
        "latest_draft": values.get("draft_answer", ""),
        "critique": values.get("critique", ""),
        "needs_revision": bool(values.get("needs_revision")),
        "ever_needed_revision": bool(values.get("ever_needed_revision")),
        "revision_count": values.get("loop_count", 0),
        "events": events,
        "timings_ms": timings,
        "node_total_ms": round(sum(e["duration_ms"] for e in timings), 2),
        "invoke_durations_ms": invoke_durations,
        "active_pipeline_ms": round(sum(invoke_durations), 2),
        "final_answer": None if is_pending else values.get("final_answer"),
        "identity_warnings": warnings,
    }


def as_json(data: dict | list) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)
