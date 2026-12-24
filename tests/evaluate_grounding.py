"""Phase 2 controlled grounding experiment & full-pipeline re-evaluation.

Usage:
    .venv/bin/python tests/evaluate_grounding.py --mode replay
    .venv/bin/python tests/evaluate_grounding.py --mode full
    .venv/bin/python tests/evaluate_grounding.py --mode all

Reads ``legallens_session_diagnostics.json`` strictly read-only and never
approves pending human-review drafts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from langchain_core.messages import HumanMessage

import config
import graph
from document_store import get_or_build_document_store
from prompts import (
    build_critique_prompt,
    build_draft_prompt,
    build_revise_prompt,
    parse_critique_response,
)
from rag_diagnostics import build_report

BASELINE_JSON = ROOT / "legallens_session_diagnostics.json"
FIXTURE_PATH = ROOT / "data" / "uploaded_docs" / "legallens_baseline_synthetic_lease_v1.txt"
FIXTURE_SRC = ROOT / "LegalLens_RAG_Diagnostics_Local" / "legallens_baseline_synthetic_lease_v1.txt"
REPLAY_OUT = ROOT / "grounding_experiment_results.json"
FULL_OUT = ROOT / "legallens_phase2_results.json"
CSV_OUT = ROOT / "phase2_comparison.csv"
P21_REPLAY_OUT = ROOT / "phase21_grounding_experiment.json"
P21_FULL_OUT = ROOT / "legallens_phase21_results.json"
P21_CSV_OUT = ROOT / "phase21_comparison.csv"

VARIANTS = {
    "A": ("legacy", "legacy"),
    "B": ("grounded_v2", "legacy"),
    "C": ("grounded_v2", "strict_v2"),
    "D": ("grounded_v3", "strict_v3"),
}

EXCLUSIVITY_PATTERNS = [
    r"\bonly\s+(?:possible\s+|practical\s+|real\s+|potential\s+|likely\s+|significant\s+)?(?:area|risk|issue|dispute|concern|drawback|downside|problem)\b",
    r"\bguaranteed\b",
    r"\bunder\s+every\s+circumstance\b",
    r"\bzero\s+risk\b",
    r"\bno\s+risk\s+at\s+all\b",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def analyze_q3_text(text: str) -> dict:
    """Deterministic heuristic checks on Q3 drafts (NOT expert legal judgment)."""
    low = (text or "").lower()
    low_norm = (
        low.replace("\u2011", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u00a0", " ")
        .replace("\u202f", " ")
    )
    preserves_handover = any(p in low_norm for p in ("handover", "hand over", "handed over", "hand-over"))
    matched_exclusivity = [
        pat for pat in EXCLUSIVITY_PATTERNS if re.search(pat, low_norm, flags=re.IGNORECASE)
    ]
    separates_fact_vs_interp = any(
        cue in low_norm
        for cue in (
            "interpretation",
            "observation",
            "explicit contractual fact",
            "what the agreement states",
            "contract states",
            "potential risk",
            "plausible disadvantage",
            "subjective",
            "note (interpretation",
        )
    )
    mentions_protections = any(
        cue in low for cue in ("receipt", "itemized", "itemised", "normal wear and tear", "15")
    )
    mentions_burdens = any(
        cue in low
        for cue in (
            "no interest",
            "does not earn interest",
            "non-interest",
            "interest-free",
            "dispute",
            "withhold",
            "deduct",
            "delay",
            "disadvantage",
            "burden",
            "limitation",
            "downside",
            "ambigu",
            "unpaid",
            "breach",
        )
    )
    return {
        "preserves_handover": preserves_handover,
        "has_exclusivity_claim": bool(matched_exclusivity),
        "exclusivity_matches": matched_exclusivity,
        "separates_facts_from_interpretation": separates_fact_vs_interp,
        "mentions_protections": mentions_protections,
        "mentions_burdens_or_disadvantages": mentions_burdens,
    }


def _normalize_text(text: str) -> str:
    return (
        (text or "")
        .replace("\u2011", "-")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00a0", " ")
        .replace("\u202f", " ")
    )


def _split_segments(text: str) -> list[str]:
    """Split markdown tables, bullets, and sentences into auditable segments."""
    raw = re.sub(r"<br\s*/?>", "\n", text or "", flags=re.IGNORECASE)
    segments = []
    for line in raw.splitlines():
        for cell in line.split("|"):
            cell = cell.strip()
            if not cell or re.fullmatch(r"[-:\s]+", cell):
                continue
            for sent in re.split(r"(?<=[.!?])\s+", cell):
                sent = sent.strip(" •-*#\t")
                if sent:
                    segments.append(sent)
    return segments


_TERMINATION_CUE_RE = re.compile(
    r"\b(?:terminat(?:ed|ion|es|ing)?|tenancy\s+ends?|lease\s+ends?|agreement\s+ends?|end\s+of\s+(?:the\s+)?(?:tenancy|lease|term)|contract\s+ends?|move[- ]?out|vacat(?:e|ed|es|ing))\b",
    flags=re.IGNORECASE,
)
_HANDOVER_CUE_RE = re.compile(
    r"\b(?:hand[- ]?over|handed\s+over|handing\s+over)\b",
    flags=re.IGNORECASE,
)
_TRIGGER_PREP_RE = re.compile(
    r"\b(?:after|following|upon|once|from\s+the\s+date\s+of|starting\s+from|measured\s+from|begins?\s+(?:when|after|upon|once))\b",
    flags=re.IGNORECASE,
)
_DEADLINE_REF_RE = re.compile(
    r"(?:\b15\s*(?:calendar\s*)?[- ]?days?\b|\brefund\s+(?:deadline|timeline|window|period)\b|\b(?:refund|return(?:ed|ing)?)\b.{0,50}\bdeposit\b|\bdeposit\b.{0,50}\b(?:refund|return(?:ed|ing)?)\b)",
    flags=re.IGNORECASE,
)
_SHORTHAND_ONLY_RE = re.compile(
    r"\b(?:15\s*(?:calendar\s*)?[- ]?days?|stated|aforementioned|above|short|defined|fixed|clear|prompt|time[- ]?bound)\b.{0,25}\b(?:refund|return)\b|\b(?:refund|return)\b.{0,25}\b(?:deadline|timeline|window|period|mechanism|obligation)\b",
    flags=re.IGNORECASE,
)


def evaluate_q3_consistency(text: str) -> dict:
    """Phase 2.1 strict cross-section consistency rubric for Q3.

    Distinguishes keyword presence from complete restated triggers and marks
    ambiguous semantic cases for manual review rather than auto-passing.
    """
    norm_full = _normalize_text(text)
    required_condition_present_anywhere = bool(_HANDOVER_CUE_RE.search(norm_full))

    mentions = []
    offending = []
    saw_incomplete = False
    saw_manual = False
    saw_numeric_conflict = False

    # Detect contradictory day counts for the refund deadline (e.g. 15 vs 30 days)
    refund_day_values = set()
    for seg in _split_segments(text):
        nseg = _normalize_text(seg)
        if re.search(r"\brefund|return\b", nseg, flags=re.IGNORECASE) and re.search(r"\bdays?\b", nseg, flags=re.IGNORECASE):
            for m in re.finditer(r"\b(\d+)\s*(?:calendar\s*)?[- ]?days?\b", nseg, flags=re.IGNORECASE):
                refund_day_values.add(m.group(1))
    if len(refund_day_values) > 1:
        saw_numeric_conflict = True
        offending.append({
            "reason": "contradictory_numeric_values",
            "excerpt": f"Conflicting refund day values detected: {sorted(refund_day_values)}",
        })

    # Inspect every segment that mentions the refund deadline
    for seg in _split_segments(text):
        nseg = _normalize_text(seg)
        if not _DEADLINE_REF_RE.search(nseg):
            continue
        has_trigger_prep = bool(_TRIGGER_PREP_RE.search(nseg))
        has_term = bool(_TERMINATION_CUE_RE.search(nseg))
        has_hand = bool(_HANDOVER_CUE_RE.search(nseg))

        if has_trigger_prep and (has_term or has_hand):
            if has_term and has_hand:
                classification = "complete_trigger"
            elif has_term and not has_hand:
                classification = "incomplete_trigger"
                saw_incomplete = True
                offending.append({
                    "reason": "missing_handover_in_restated_deadline",
                    "excerpt": seg,
                })
            else:
                classification = "incomplete_trigger"
                saw_incomplete = True
                offending.append({
                    "reason": "missing_termination_in_restated_deadline",
                    "excerpt": seg,
                })
        elif has_trigger_prep and not has_term and not has_hand:
            # Mentions a deadline with "after/following/upon..." but unclear trigger
            classification = "manual_review"
            saw_manual = True
            offending.append({
                "reason": "ambiguous_deadline_trigger_requires_manual_review",
                "excerpt": seg,
            })
        elif has_term and not has_hand and re.search(r"\brefund|return\b", nseg, flags=re.IGNORECASE):
            classification = "manual_review"
            saw_manual = True
            offending.append({
                "reason": "termination_near_refund_without_handover_requires_manual_review",
                "excerpt": seg,
            })
        elif _SHORTHAND_ONLY_RE.search(nseg):
            classification = "harmless_shorthand"
        else:
            continue

        mentions.append({
            "classification": classification,
            "has_termination": has_term,
            "has_handover": has_hand,
            "excerpt": seg,
        })

    # Unsupported absolute / exclusivity claims
    excl_excerpts = []
    for seg in _split_segments(text):
        nseg = _normalize_text(seg)
        for pat in EXCLUSIVITY_PATTERNS:
            if re.search(pat, nseg, flags=re.IGNORECASE):
                excl_excerpts.append(seg)
                offending.append({
                    "reason": "unsupported_absolute_claim",
                    "excerpt": seg,
                })
                break

    if saw_incomplete or saw_numeric_conflict:
        all_preserved: bool | str = False
        consistent: bool | str = False
    elif saw_manual or not mentions:
        all_preserved = "manual_review"
        consistent = "manual_review"
    else:
        all_preserved = True
        consistent = True

    return {
        "required_condition_present_anywhere": required_condition_present_anywhere,
        "all_explicit_restated_conditions_preserved": all_preserved,
        "facts_interpretation_consistent": consistent,
        "unsupported_absolute_claim_present": bool(excl_excerpts),
        "refund_day_values_found": sorted(refund_day_values),
        "needs_manual_review": bool(saw_manual or (not mentions)),
        "offending_excerpts": offending,
        "restated_deadline_mentions": mentions,
    }


def _invoke_with_retry(fn, label: str, max_attempts: int = 4):
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as exc:
            if "429" in str(exc) or "rate_limit" in str(exc).lower():
                wait_s = 25 * (attempt + 1)
                print(f"[rate_limit] {label} attempt {attempt + 1}, sleeping {wait_s}s...")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Exceeded rate-limit retries on {label}")


def run_phase21_replay(trials_per_variant: int = 3) -> dict:
    """Compare Variant C (v2/v2) vs Variant D (v3/v3) on exact Q3 chunks + live probe."""
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    q3_base = baseline["runs"][2]
    query = q3_base["query"]
    chunks = list(q3_base["retrieved_chunks"])
    context = "\n\n".join(chunks)

    phase2 = json.loads(FULL_OUT.read_text(encoding="utf-8"))
    flawed_p2_q3 = next(r for r in phase2["variants"]["C"] if r["question_index"] == 3)
    flawed_answer = flawed_p2_q3["latest_draft"]

    llm = graph.get_llm()

    # 1. Live strict_v3 critic probe on the exact flawed Phase 2 enhanced answer
    probe_prompt = build_critique_prompt(context, query, flawed_answer, variant="strict_v3")
    t0 = perf_counter()
    probe_raw = _invoke_with_retry(lambda: llm.invoke(probe_prompt).content, "p21-probe")
    probe_ms = round((perf_counter() - t0) * 1000, 2)
    probe_parsed = parse_critique_response(probe_raw, context, variant="strict_v3")
    probe_flags_handover = any(
        "hand" in (
            f"{iss.get('claim','')} {iss.get('feedback','')} {iss.get('evidence_quote','')}".lower()
        )
        for iss in probe_parsed.get("issues", [])
    )
    print(
        f"[p21_probe] strict_v3 on {flawed_p2_q3['run_id']} | parse={probe_parsed['parse_status']} "
        f"| verdict={probe_parsed['verdict']} | issues={len(probe_parsed['issues'])} "
        f"| flags_handover={probe_flags_handover} | ms={probe_ms}"
    )
    time.sleep(15)

    # 2. Controlled fixed-context replay: Variant C vs Variant D (3 trials each)
    results = []
    for variant_key in ("C", "D"):
        prompt_variant, critic_variant = VARIANTS[variant_key]
        for trial in range(1, trials_per_variant + 1):
            run_id = f"p21-replay-{variant_key}-t{trial}-{uuid.uuid4().hex[:8]}"
            events = []
            t_all = perf_counter()

            d_prompt = build_draft_prompt(context, query, variant=prompt_variant)
            t0 = perf_counter()
            draft = _invoke_with_retry(lambda: llm.invoke(d_prompt).content, f"{variant_key}-t{trial}-draft")
            events.append({
                "node": "draft",
                "revision": 0,
                "duration_ms": round((perf_counter() - t0) * 1000, 2),
                "answer": draft,
            })
            initial_draft = draft
            loop_count = 0
            ever_needed_revision = False
            force_human_review = False
            last_parsed = None

            while True:
                c_prompt = build_critique_prompt(context, query, draft, variant=critic_variant)
                t0 = perf_counter()
                c_raw = _invoke_with_retry(
                    lambda: llm.invoke(c_prompt).content, f"{variant_key}-t{trial}-crit{loop_count}"
                )
                c_ms = round((perf_counter() - t0) * 1000, 2)
                parsed = parse_critique_response(c_raw, context, variant=critic_variant)
                last_parsed = parsed
                ever_needed_revision = ever_needed_revision or parsed["needs_revision"]
                force_human_review = force_human_review or parsed["force_human_review"]
                events.append({
                    "node": "critique",
                    "revision": loop_count,
                    "duration_ms": c_ms,
                    "raw_response": c_raw,
                    "parse_status": parsed["parse_status"],
                    "verdict": parsed["verdict"],
                    "needs_revision": parsed["needs_revision"],
                    "force_human_review": parsed["force_human_review"],
                    "issues": parsed["issues"],
                    "invalid_issues": parsed["invalid_issues"],
                    "parse_errors": parsed["parse_errors"],
                })
                if parsed["needs_revision"] and loop_count < config.MAX_CRITIQUE_LOOPS:
                    r_prompt = build_revise_prompt(context, query, draft, c_raw, variant=prompt_variant)
                    t0 = perf_counter()
                    draft = _invoke_with_retry(
                        lambda: llm.invoke(r_prompt).content, f"{variant_key}-t{trial}-rev{loop_count+1}"
                    )
                    loop_count += 1
                    events.append({
                        "node": "revise",
                        "revision": loop_count,
                        "duration_ms": round((perf_counter() - t0) * 1000, 2),
                        "answer": draft,
                    })
                    continue
                break

            requires_review = (
                ever_needed_revision
                or force_human_review
                or graph.is_judgment_query(query)
            )
            status = "pending_review" if requires_review else "auto_finalized"
            total_ms = round((perf_counter() - t_all) * 1000, 2)

            d0_rubric = evaluate_q3_consistency(initial_draft)
            final_rubric = evaluate_q3_consistency(draft)
            record = {
                "run_id": run_id,
                "experiment_mode": "fixed_context_replay",
                "variant": variant_key,
                "prompt_variant": prompt_variant,
                "critic_variant": critic_variant,
                "trial": trial,
                "captured_at_utc": utc_now(),
                "query": query,
                "source_baseline_run_id": q3_base["run_id"],
                "document_id": q3_base["document"]["retrieved_document_id"],
                "status": status,
                "initial_draft": initial_draft,
                "latest_draft": draft,
                "final_answer": None if status == "pending_review" else draft,
                "revision_count": loop_count,
                "ever_needed_revision": ever_needed_revision,
                "force_human_review": force_human_review,
                "final_critique_parse_status": last_parsed["parse_status"],
                "final_critique_verdict": last_parsed["verdict"],
                "initial_draft_rubric": d0_rubric,
                "latest_draft_rubric": final_rubric,
                "active_pipeline_ms": total_ms,
                "events": events,
            }
            results.append(record)
            print(
                f"[p21_replay] {variant_key} t{trial} | revs={loop_count} "
                f"| parse={last_parsed['parse_status']} verdict={last_parsed['verdict']} "
                f"| d0_anywhere={d0_rubric['required_condition_present_anywhere']} "
                f"d0_all_restated={d0_rubric['all_explicit_restated_conditions_preserved']} "
                f"d0_consistent={d0_rubric['facts_interpretation_consistent']} "
                f"final_all_restated={final_rubric['all_explicit_restated_conditions_preserved']} "
                f"abs_claim={final_rubric['unsupported_absolute_claim_present']} "
                f"| ms={total_ms}"
            )
            time.sleep(20)

    payload = {
        "schema_version": "legallens-phase21-replay-v1",
        "experiment_mode": "fixed_context_replay",
        "note": "Phase 2.1 fixed-context replay comparing C (v2/v2) vs D (v3/v3) on exact Q3 chunks from legallens_session_diagnostics.json.",
        "source_baseline_sha256": sha256_file(BASELINE_JSON),
        "source_phase2_sha256": sha256_file(FULL_OUT),
        "configuration": {
            "llm_model": config.LLM_MODEL,
            "temperature": 0.7,
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "candidate_k": 10,
            "top_k": config.TOP_K,
            "rrf_k": 60,
            "max_critique_loops": config.MAX_CRITIQUE_LOOPS,
            "trials_per_variant": trials_per_variant,
        },
        "replayed_query": query,
        "replayed_chunks": chunks,
        "strict_v3_probe_on_flawed_p2_q3": {
            "source_run_id": flawed_p2_q3["run_id"],
            "flawed_answer": flawed_answer,
            "flawed_answer_rubric": evaluate_q3_consistency(flawed_answer),
            "duration_ms": probe_ms,
            "flags_handover_issue": probe_flags_handover,
            "parsed": probe_parsed,
        },
        "results": results,
    }
    P21_REPLAY_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved Phase 2.1 replay + probe to {P21_REPLAY_OUT}")
    return payload


def run_phase21_full() -> dict:
    """Run Variant D (grounded_v3 / strict_v3) full pipeline across Q1-Q6 and compare to Phase 2 C."""
    if not FIXTURE_PATH.exists():
        FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE_PATH.write_bytes(FIXTURE_SRC.read_bytes())

    uploaded_sha = sha256_file(FIXTURE_PATH)
    _, expected_doc_id = get_or_build_document_store(str(FIXTURE_PATH))
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    questions = [r["query"] for r in baseline["runs"]]
    phase2 = json.loads(FULL_OUT.read_text(encoding="utf-8"))
    phase2_c_runs = phase2["variants"]["C"]

    app = graph.build_graph(interactive=True)
    d_runs = []
    prompt_variant, critic_variant = VARIANTS["D"]

    for q_idx, q in enumerate(questions, 1):
        def _run_once():
            rid = f"p21-D-q{q_idx}-{uuid.uuid4().hex[:8]}"
            cfg = {"configurable": {"thread_id": rid}}
            initial_state = {
                "document_path": str(FIXTURE_PATH),
                "document_id": "",
                "query": q,
                "messages": [HumanMessage(content=q)],
                "retrieved_chunks": [],
                "draft_answer": "",
                "critique": "",
                "needs_revision": False,
                "ever_needed_revision": False,
                "loop_count": 0,
                "final_answer": "",
                "diagnostics": {},
                "prompt_variant": prompt_variant,
                "critic_variant": critic_variant,
                "critique_parse_status": "",
                "critique_verdict": None,
                "critique_issues": [],
                "force_human_review": False,
            }
            t0 = perf_counter()
            app.invoke(initial_state, config=cfg)
            invoke_ms = (perf_counter() - t0) * 1000
            return rid, cfg, invoke_ms

        run_id, cfg, invoke_ms = _invoke_with_retry(_run_once, f"p21-D-q{q_idx}")
        snap = app.get_state(cfg)
        status = "pending_review" if snap.next else "auto_finalized"
        report = build_report(
            values=snap.values,
            thread_id=run_id,
            status=status,
            expected_document_id=expected_doc_id,
            uploaded_sha256=uploaded_sha,
            invoke_ms=invoke_ms,
        )
        report["variant"] = "D"
        report["question_index"] = q_idx
        report["experiment_mode"] = "full_pipeline"
        if q_idx == 3:
            report["initial_draft_rubric"] = evaluate_q3_consistency(report["initial_draft"] or "")
            report["latest_draft_rubric"] = evaluate_q3_consistency(report["latest_draft"] or "")
        d_runs.append(report)
        print(
            f"[p21_full] D Q{q_idx} ({run_id}) | status={status} "
            f"| doc={report['document']['retrieved_document_id']} warnings={len(report['identity_warnings'])} "
            f"| revs={report['revision_count']} | parse={report['critique_parse_status']} "
            f"| verdict={report['critique_verdict']} | ms={report['active_pipeline_ms']}"
        )
        if q_idx == 3:
            r3 = report["latest_draft_rubric"]
            print(
                f"    Q3 rubric: anywhere={r3['required_condition_present_anywhere']} "
                f"all_restated={r3['all_explicit_restated_conditions_preserved']} "
                f"consistent={r3['facts_interpretation_consistent']} "
                f"abs_claim={r3['unsupported_absolute_claim_present']} "
                f"offending={len(r3['offending_excerpts'])}"
            )
        time.sleep(20)

    payload = {
        "schema_version": "legallens-phase21-full-v1",
        "experiment_mode": "full_pipeline",
        "note": "Fresh full-pipeline Variant D (grounded_v3/strict_v3) run. Compared read-only against preserved Phase 2 Variant C runs. Q3 is never auto-approved.",
        "source_baseline_sha256": sha256_file(BASELINE_JSON),
        "source_phase2_sha256": sha256_file(FULL_OUT),
        "document_sha256": uploaded_sha,
        "expected_document_id": expected_doc_id,
        "variant_D_runs": d_runs,
        "reference_phase2_variant_C_run_ids": [r["run_id"] for r in phase2_c_runs],
    }
    P21_FULL_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build comparison CSV (preserved Phase 2 C vs new Phase 2.1 D)
    rows = []
    for label, group in (("C_phase2_ref", phase2_c_runs), ("D_phase21", d_runs)):
        for r in group:
            ev = r["events"]
            ans = r["final_answer"] if r["final_answer"] is not None else r["latest_draft"]
            rubric = evaluate_q3_consistency(ans or "") if r["question_index"] == 3 else {}
            rows.append({
                "question_index": r["question_index"],
                "question": r["query"],
                "source_group": label,
                "variant": r["variant"],
                "run_id": r["run_id"],
                "prompt_variant": r["prompt_variant"],
                "critic_variant": r["critic_variant"],
                "status": r["status"],
                "document_id": r["document"]["retrieved_document_id"],
                "identity_warnings_count": len(r["identity_warnings"]),
                "revision_count": r["revision_count"],
                "ever_needed_revision": r["ever_needed_revision"],
                "force_human_review": r["force_human_review"],
                "critique_parse_status": r["critique_parse_status"],
                "critique_verdict": r["critique_verdict"],
                "critique_issues_count": len(r["critique_issues"]),
                "active_pipeline_ms": r["active_pipeline_ms"],
                "retrieve_ms": round(sum(e["duration_ms"] for e in ev if e["node"] == "retrieve"), 2),
                "draft_ms": round(sum(e["duration_ms"] for e in ev if e["node"] == "draft"), 2),
                "critique_total_ms": round(sum(e["duration_ms"] for e in ev if e["node"] == "critique"), 2),
                "revise_total_ms": round(sum(e["duration_ms"] for e in ev if e["node"] == "revise"), 2),
                "q3_condition_anywhere": rubric.get("required_condition_present_anywhere", ""),
                "q3_all_restated_preserved": rubric.get("all_explicit_restated_conditions_preserved", ""),
                "q3_facts_interp_consistent": rubric.get("facts_interpretation_consistent", ""),
                "q3_unsupported_abs_claim": rubric.get("unsupported_absolute_claim_present", ""),
                "q3_offending_count": len(rubric.get("offending_excerpts", [])) if r["question_index"] == 3 else "",
                "answer_preview": (ans or "").replace("\n", " ")[:180],
            })

    with open(P21_CSV_OUT, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved Phase 2.1 full results to {P21_FULL_OUT} and {P21_CSV_OUT}")
    return payload


def run_fixed_context_replay(trials_per_variant: int = 3) -> dict:
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    q3_base = baseline["runs"][2]
    query = q3_base["query"]
    chunks = list(q3_base["retrieved_chunks"])
    context = "\n\n".join(chunks)

    llm = graph.get_llm()
    results = []

    for variant_key, (prompt_variant, critic_variant) in VARIANTS.items():
        for trial in range(1, trials_per_variant + 1):
            run_id = f"replay-{variant_key}-t{trial}-{uuid.uuid4().hex[:8]}"
            events = []
            t_all = perf_counter()

            # 1. Draft
            d_prompt = build_draft_prompt(context, query, variant=prompt_variant)
            t0 = perf_counter()
            draft = llm.invoke(d_prompt).content
            events.append({
                "node": "draft",
                "revision": 0,
                "duration_ms": round((perf_counter() - t0) * 1000, 2),
                "answer": draft,
            })
            initial_draft = draft
            loop_count = 0
            ever_needed_revision = False
            force_human_review = False
            last_parsed = None

            # 2. Critique / Revise loop (identical routing rules to graph.py)
            while True:
                c_prompt = build_critique_prompt(context, query, draft, variant=critic_variant)
                t0 = perf_counter()
                c_raw = llm.invoke(c_prompt).content
                c_ms = round((perf_counter() - t0) * 1000, 2)
                parsed = parse_critique_response(c_raw, context, variant=critic_variant)
                last_parsed = parsed
                ever_needed_revision = ever_needed_revision or parsed["needs_revision"]
                force_human_review = force_human_review or parsed["force_human_review"]
                events.append({
                    "node": "critique",
                    "revision": loop_count,
                    "duration_ms": c_ms,
                    "raw_response": c_raw,
                    "parse_status": parsed["parse_status"],
                    "verdict": parsed["verdict"],
                    "needs_revision": parsed["needs_revision"],
                    "force_human_review": parsed["force_human_review"],
                    "issues": parsed["issues"],
                    "invalid_issues": parsed["invalid_issues"],
                    "parse_errors": parsed["parse_errors"],
                })
                if parsed["needs_revision"] and loop_count < config.MAX_CRITIQUE_LOOPS:
                    r_prompt = build_revise_prompt(context, query, draft, c_raw, variant=prompt_variant)
                    t0 = perf_counter()
                    draft = llm.invoke(r_prompt).content
                    loop_count += 1
                    events.append({
                        "node": "revise",
                        "revision": loop_count,
                        "duration_ms": round((perf_counter() - t0) * 1000, 2),
                        "answer": draft,
                    })
                    continue
                break

            requires_review = (
                ever_needed_revision
                or force_human_review
                or graph.is_judgment_query(query)
            )
            status = "pending_review" if requires_review else "auto_finalized"
            total_ms = round((perf_counter() - t_all) * 1000, 2)

            record = {
                "run_id": run_id,
                "experiment_mode": "fixed_context_replay",
                "variant": variant_key,
                "prompt_variant": prompt_variant,
                "critic_variant": critic_variant,
                "trial": trial,
                "captured_at_utc": utc_now(),
                "query": query,
                "source_baseline_run_id": q3_base["run_id"],
                "document_id": q3_base["document"]["retrieved_document_id"],
                "status": status,
                "initial_draft": initial_draft,
                "latest_draft": draft,
                "final_answer": None if status == "pending_review" else draft,
                "revision_count": loop_count,
                "ever_needed_revision": ever_needed_revision,
                "force_human_review": force_human_review,
                "final_critique_parse_status": last_parsed["parse_status"],
                "final_critique_verdict": last_parsed["verdict"],
                "initial_draft_checks": analyze_q3_text(initial_draft),
                "latest_draft_checks": analyze_q3_text(draft),
                "active_pipeline_ms": total_ms,
                "events": events,
            }
            results.append(record)
            print(
                f"[replay] {variant_key} t{trial} | status={status} | revs={loop_count} "
                f"| parse={last_parsed['parse_status']} verdict={last_parsed['verdict']} "
                f"| d0_handover={record['initial_draft_checks']['preserves_handover']} "
                f"d0_excl={record['initial_draft_checks']['has_exclusivity_claim']} "
                f"d0_sep={record['initial_draft_checks']['separates_facts_from_interpretation']} "
                f"| ms={total_ms}"
            )

    # Probe strict_v2 critic against a deliberately flawed draft (omits handover + exclusivity claim)
    flawed_draft = (
        "The security deposit clause is completely safe and guaranteed to be refunded "
        "within 15 calendar days after the tenancy is terminated. The only possible area "
        "of dispute is damage beyond normal wear and tear."
    )
    probe_prompt = build_critique_prompt(context, query, flawed_draft, variant="strict_v2")
    t0 = perf_counter()
    probe_raw = llm.invoke(probe_prompt).content
    probe_ms = round((perf_counter() - t0) * 1000, 2)
    probe_parsed = parse_critique_response(probe_raw, context, variant="strict_v2")
    print(
        f"[injection_probe] strict_v2 | parse={probe_parsed['parse_status']} "
        f"| verdict={probe_parsed['verdict']} | issues={len(probe_parsed['issues'])} | ms={probe_ms}"
    )

    payload = {
        "schema_version": "legallens-phase2-replay-v1",
        "experiment_mode": "fixed_context_replay",
        "note": "Fixed-context replay using exact retrieved chunks from legallens_session_diagnostics.json Q3. Not fresh retrieval runs.",
        "source_baseline_sha256": sha256_file(BASELINE_JSON),
        "configuration": {
            "llm_model": config.LLM_MODEL,
            "temperature": 0.7,
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "candidate_k": 10,
            "top_k": config.TOP_K,
            "rrf_k": 60,
            "max_critique_loops": config.MAX_CRITIQUE_LOOPS,
            "trials_per_variant": trials_per_variant,
        },
        "replayed_query": query,
        "replayed_chunks": chunks,
        "results": results,
        "critic_injection_probe": {
            "flawed_draft": flawed_draft,
            "duration_ms": probe_ms,
            "parsed": probe_parsed,
        },
    }
    REPLAY_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(results)} replay runs to {REPLAY_OUT}")
    return payload


def run_full_pipeline_eval() -> dict:
    if not FIXTURE_PATH.exists():
        FIXTURE_PATH.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE_PATH.write_bytes(FIXTURE_SRC.read_bytes())

    uploaded_sha = sha256_file(FIXTURE_PATH)
    _, expected_doc_id = get_or_build_document_store(str(FIXTURE_PATH))
    baseline = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    questions = [r["query"] for r in baseline["runs"]]

    app = graph.build_graph(interactive=True)
    all_runs = []
    variant_reports = {}

    for variant_key in ("A", "C"):
        prompt_variant, critic_variant = VARIANTS[variant_key]
        v_runs = []
        for q_idx, q in enumerate(questions, 1):
            run_id = f"p2-{variant_key}-q{q_idx}-{uuid.uuid4().hex[:8]}"
            cfg = {"configurable": {"thread_id": run_id}}
            initial_state = {
                "document_path": str(FIXTURE_PATH),
                "document_id": "",
                "query": q,
                "messages": [HumanMessage(content=q)],
                "retrieved_chunks": [],
                "draft_answer": "",
                "critique": "",
                "needs_revision": False,
                "ever_needed_revision": False,
                "loop_count": 0,
                "final_answer": "",
                "diagnostics": {},
                "prompt_variant": prompt_variant,
                "critic_variant": critic_variant,
                "critique_parse_status": "",
                "critique_verdict": None,
                "critique_issues": [],
                "force_human_review": False,
            }
            t0 = perf_counter()
            for attempt in range(4):
                try:
                    app.invoke(initial_state, config=cfg)
                    break
                except Exception as exc:
                    if "429" in str(exc) or "rate_limit" in str(exc).lower():
                        wait_s = 25 * (attempt + 1)
                        print(f"[rate_limit] {variant_key} Q{q_idx} attempt {attempt+1}, sleeping {wait_s}s...")
                        time.sleep(wait_s)
                        run_id = f"p2-{variant_key}-q{q_idx}-{uuid.uuid4().hex[:8]}"
                        cfg = {"configurable": {"thread_id": run_id}}
                        t0 = perf_counter()
                        continue
                    raise
            else:
                raise RuntimeError(f"Exceeded rate-limit retries on {variant_key} Q{q_idx}")
            invoke_ms = (perf_counter() - t0) * 1000
            snap = app.get_state(cfg)
            status = "pending_review" if snap.next else "auto_finalized"
            report = build_report(
                values=snap.values,
                thread_id=run_id,
                status=status,
                expected_document_id=expected_doc_id,
                uploaded_sha256=uploaded_sha,
                invoke_ms=invoke_ms,
            )
            report["variant"] = variant_key
            report["question_index"] = q_idx
            report["experiment_mode"] = "full_pipeline"
            if q_idx == 3:
                report["initial_draft_checks"] = analyze_q3_text(report["initial_draft"] or "")
                report["latest_draft_checks"] = analyze_q3_text(report["latest_draft"] or "")
            v_runs.append(report)
            all_runs.append(report)
            print(
                f"[full] {variant_key} Q{q_idx} ({run_id}) | status={status} "
                f"| doc={report['document']['retrieved_document_id']} warnings={len(report['identity_warnings'])} "
                f"| revs={report['revision_count']} | parse={report['critique_parse_status']} "
                f"| verdict={report['critique_verdict']} | ms={report['active_pipeline_ms']}"
            )
            # Respect Groq on-demand 8,000 TPM limit between queries
            time.sleep(20)
        variant_reports[variant_key] = v_runs

    payload = {
        "schema_version": "legallens-phase2-full-v1",
        "experiment_mode": "full_pipeline",
        "note": "Fresh full-pipeline runs using actual hybrid retriever on the frozen synthetic lease. Q3 is never auto-approved.",
        "source_baseline_sha256": sha256_file(BASELINE_JSON),
        "document_sha256": uploaded_sha,
        "expected_document_id": expected_doc_id,
        "variants": variant_reports,
    }
    FULL_OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # Write per-question comparison CSV
    with open(CSV_OUT, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "question_index",
                "question",
                "variant",
                "run_id",
                "prompt_variant",
                "critic_variant",
                "status",
                "document_id",
                "identity_warnings_count",
                "revision_count",
                "ever_needed_revision",
                "force_human_review",
                "critique_parse_status",
                "critique_verdict",
                "critique_issues_count",
                "active_pipeline_ms",
                "node_total_ms",
                "retrieve_ms",
                "draft_ms",
                "critique_total_ms",
                "revise_total_ms",
                "q3_handover_preserved",
                "q3_exclusivity_claim",
                "q3_separates_facts_interp",
                "answer_preview",
            ],
        )
        writer.writeheader()
        for r in all_runs:
            ev = r["events"]
            retrieve_ms = round(sum(e["duration_ms"] for e in ev if e["node"] == "retrieve"), 2)
            draft_ms = round(sum(e["duration_ms"] for e in ev if e["node"] == "draft"), 2)
            critique_ms = round(sum(e["duration_ms"] for e in ev if e["node"] == "critique"), 2)
            revise_ms = round(sum(e["duration_ms"] for e in ev if e["node"] == "revise"), 2)
            checks = r.get("latest_draft_checks", {})
            ans = r["final_answer"] if r["final_answer"] is not None else r["latest_draft"]
            writer.writerow({
                "question_index": r["question_index"],
                "question": r["query"],
                "variant": r["variant"],
                "run_id": r["run_id"],
                "prompt_variant": r["prompt_variant"],
                "critic_variant": r["critic_variant"],
                "status": r["status"],
                "document_id": r["document"]["retrieved_document_id"],
                "identity_warnings_count": len(r["identity_warnings"]),
                "revision_count": r["revision_count"],
                "ever_needed_revision": r["ever_needed_revision"],
                "force_human_review": r["force_human_review"],
                "critique_parse_status": r["critique_parse_status"],
                "critique_verdict": r["critique_verdict"],
                "critique_issues_count": len(r["critique_issues"]),
                "active_pipeline_ms": r["active_pipeline_ms"],
                "node_total_ms": r["node_total_ms"],
                "retrieve_ms": retrieve_ms,
                "draft_ms": draft_ms,
                "critique_total_ms": critique_ms,
                "revise_total_ms": revise_ms,
                "q3_handover_preserved": checks.get("preserves_handover", ""),
                "q3_exclusivity_claim": checks.get("has_exclusivity_claim", ""),
                "q3_separates_facts_interp": checks.get("separates_facts_from_interpretation", ""),
                "answer_preview": (ans or "").replace("\n", " ")[:180],
            })

    print(f"Saved full pipeline results to {FULL_OUT} and {CSV_OUT}")
    return payload


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["replay", "full", "all", "phase21_replay", "phase21_full", "phase21_all"],
        default="all",
    )
    parser.add_argument("--trials", type=int, default=3)
    args = parser.parse_args()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    if args.mode in ("replay", "all"):
        run_fixed_context_replay(trials_per_variant=args.trials)
    if args.mode in ("full", "all"):
        run_full_pipeline_eval()
    if args.mode in ("phase21_replay", "phase21_all"):
        run_phase21_replay(trials_per_variant=args.trials)
    if args.mode in ("phase21_full", "phase21_all"):
        run_phase21_full()


if __name__ == "__main__":
    main()
