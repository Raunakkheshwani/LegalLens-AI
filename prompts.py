"""Reusable prompt templates and deterministic structured critic parsing.

Phase 2 preserves the exact Phase 1 prompts under the ``legacy`` variant and
adds ``grounded_v2`` (generation/revision) and ``strict_v2`` (question-aware
structured JSON critique) behind explicit variant flags.
"""
from __future__ import annotations

import json
import re
from typing import Any

VALID_PROMPT_VARIANTS = ("legacy", "grounded_v2", "grounded_v3")
VALID_CRITIC_VARIANTS = ("legacy", "strict_v2", "strict_v3")
ALLOWED_VERDICTS = ("OK", "NEEDS_REVISION")
ABSENCE_ISSUE_TYPES = {
    "missing_information",
    "incorrect_abstention",
    "unsupported_claim",
    "overconfident_conclusion",
    "fact_interpretation_blur",
    "inconsistent_condition",
}

_GROUNDING_RULES = """Follow every rule below strictly:
1. Use ONLY the supplied source context. Do not rely on outside knowledge or unstated assumptions.
2. Preserve all exceptions, conditions, deadlines, triggers, restrictions, and qualifications relevant to the question (for example, if a deadline starts after multiple events, name every event).
3. Never convert conditional permissions (e.g., "prohibited without prior written consent") into absolute prohibitions, or vice versa.
4. Clearly separate explicit contractual facts from inferred risks or interpretations (use labeled sections or explicit phrasing such as "What the agreement states:" vs. "Interpretation / potential risk:").
5. Avoid unsupported absolute or exclusivity claims such as "only possible risk", "only area of dispute", "guaranteed", "always", "never" (unless the text itself is absolute), or "under every circumstance".
6. If the context does not contain enough information to answer the question, state clearly that the information is not provided in the context rather than speculating.
7. For risk or judgment questions, discuss both tenant/party protections and plausible disadvantages or obligations supported by the text.
8. Do not present subjective legal risk assessments as verified contractual facts.
9. Where helpful, cite the relevant clause number or heading directly from the context."""

_GROUNDING_RULES_V3 = _GROUNDING_RULES + """
10. Whenever you restate a clause, deadline, right, or obligation across sections, preserve all of its contractual conditions, exceptions, and triggers.
11. Maintain strict consistency between factual sections, interpretations, tables, summaries, and conclusions — never state a rule accurately in one section and omit a required trigger or contradict it elsewhere.
12. Never omit a required trigger, qualification, or exception while simplifying or summarizing a clause.
13. Avoid repeating contractual facts unless the repetition adds useful analytical context; when referencing an already explained deadline without stating a trigger, use neutral shorthand (e.g., "the stated deadline" or "a 15-day refund deadline") rather than stating an incomplete trigger phrase.
14. When repeating a deadline or obligation together with a trigger or condition (such as "after ..."), preserve every applicable trigger or condition from the source context.
15. Avoid guarantees, exclusivity claims, or legal conclusions unsupported by the retrieved evidence."""


def validate_variants(prompt_variant: str, critic_variant: str) -> tuple[str, str]:
    if prompt_variant not in VALID_PROMPT_VARIANTS:
        raise ValueError(
            f"Unsupported RAG_PROMPT_VARIANT={prompt_variant!r}. Expected one of {VALID_PROMPT_VARIANTS}."
        )
    if critic_variant not in VALID_CRITIC_VARIANTS:
        raise ValueError(
            f"Unsupported RAG_CRITIC_VARIANT={critic_variant!r}. Expected one of {VALID_CRITIC_VARIANTS}."
        )
    return prompt_variant, critic_variant


def build_draft_prompt(context: str, query: str, variant: str = "legacy") -> str:
    if variant == "legacy":
        return f"""You are a legal document review assistant.
Using ONLY the context below, answer the user's question clearly.
If the answer isn't in the context, say so honestly — do not make anything up.

Context: 
{context}

Question: {query}

Answer:"""
    if variant == "grounded_v2":
        return f"""You are a careful legal document review assistant.
Answer the user's question accurately using ONLY the source context below.

{_GROUNDING_RULES}

Context:
{context}

Question: {query}

Answer:"""
    if variant == "grounded_v3":
        return f"""You are a careful legal document review assistant.
Answer the user's question accurately using ONLY the source context below.

{_GROUNDING_RULES_V3}

Context:
{context}

Question: {query}

Answer:"""
    raise ValueError(f"Unsupported RAG_PROMPT_VARIANT={variant!r}.")


def build_revise_prompt(
    context: str,
    query: str,
    draft_answer: str,
    critique: str,
    variant: str = "legacy",
) -> str:
    if variant == "legacy":
        return f"""You previously gave this draft answer:
{draft_answer}

A fact-checker gave this feedback:
{critique}

Using ONLY this source context:
{context}

Write a corrected, improved answer to: {query}"""
    if variant == "grounded_v2":
        return f"""You previously gave this draft answer:
{draft_answer}

A fact-checker gave this feedback:
{critique}

Rewrite the answer to fix every valid issue raised by the fact-checker while keeping every accurate, relevant detail already supported by the context. Do not introduce any new unsupported claims, omissions, or overconfident conclusions.

{_GROUNDING_RULES}

Source context:
{context}

Question: {query}

Revised Answer:"""
    if variant == "grounded_v3":
        return f"""You previously gave this draft answer:
{draft_answer}

A fact-checker gave this feedback:
{critique}

Rewrite the answer to fix every valid issue raised by the fact-checker while keeping every accurate, relevant detail already supported by the context. Check every section (factual summary, tables, interpretation, and conclusion) for internal consistency before responding. Do not introduce any new unsupported claims, missing triggers, or overconfident conclusions.

{_GROUNDING_RULES_V3}

Source context:
{context}

Question: {query}

Revised Answer:"""
    raise ValueError(f"Unsupported RAG_PROMPT_VARIANT={variant!r}.")


def build_critique_prompt(
    context: str,
    query: str,
    draft_answer: str,
    variant: str = "legacy",
) -> str:
    if variant == "legacy":
        return f"""You are a strict fact-checker reviewing a draft answer against source text.

Source context:
{context}

Draft answer:
{draft_answer}

Check: Is every claim in the draft answer directly supported by the source context?
Is anything missing or possibly wrong?

Respond in this exact format:
VERDICT: OK or NEEDS_REVISION
FEEDBACK: <your specific feedback, or "none" if OK>"""
    if variant == "strict_v2":
        return f"""You are a strict, question-aware legal fact-checker reviewing a draft answer against the source context.

User question:
{query}

Source context:
{context}

Draft answer:
{draft_answer}

Check ALL of the following independently:
1. Factual support for every material claim in the draft answer.
2. Completeness relative to the user question.
3. Preservation of all conditions, exceptions, triggers, and qualifications (for example, multi-part deadlines or conditional permissions).
4. Accuracy of every numerical value, unit, deadline, cap, and limit.
5. Any unsupported interpretations, exclusivity claims, or overconfident conclusions (such as "only risk", "only area of dispute", "guaranteed", or presenting opinion as fact).
6. Appropriate abstention when the requested information is absent from the source context.
7. Clear separation between explicit contractual facts and risk observations/interpretations.

Respond with VALID JSON ONLY (no markdown prose outside JSON, no trailing text) using one of these exact schemas:

If no issues exist:
{{"verdict": "OK", "issues": []}}

If one or more issues exist:
{{
  "verdict": "NEEDS_REVISION",
  "issues": [
    {{
      "type": "<e.g. missing_condition | unsupported_claim | overconfident_conclusion | fact_interpretation_blur | numeric_error | missing_information | incorrect_abstention | conditional_distortion | factual_error>",
      "claim": "<exact problematic claim or omission from the draft>",
      "feedback": "<specific correction required>",
      "evidence_quote": "<verbatim quote copied directly from the source context supporting this issue; empty string only if the required information is completely absent from the source context>"
    }}
  ]
}}

Rules for JSON output:
- "verdict" must be exactly "OK" or "NEEDS_REVISION".
- If "verdict" is "OK", "issues" must be [].
- If "verdict" is "NEEDS_REVISION", "issues" must contain at least one issue.
- Every non-empty "evidence_quote" must appear verbatim in the Source context above."""
    if variant == "strict_v3":
        return f"""You are a strict, question-aware legal fact-checker reviewing a draft answer against the source context.

User question:
{query}

Source context:
{context}

Draft answer:
{draft_answer}

Check ALL of the following independently:
1. Factual support for every material claim in the draft answer — evaluate EACH assertion on its own, not just whether the correct term appears once somewhere in the answer.
2. Completeness relative to the user question.
3. Preservation of all conditions, exceptions, triggers, and qualifications (for example, multi-part deadlines or conditional permissions).
4. Cross-section consistency: compare every repeated claim (deadlines, triggers, conditions, exceptions, numbers, caps, and permissions) across factual sections, tables, interpretations, summaries, and conclusions. Flag any case where a rule is stated accurately in one section but is incomplete, omits a required trigger/exception, or contradicts itself in another section (use type "inconsistent_condition" or "missing_condition" or "numeric_error").
5. Harmless shorthand vs. materially incomplete assertion: a neutral label referencing an already-explained clause (e.g. "a 15-day refund deadline") is acceptable; however, restating a deadline WITH a partial trigger phrase (e.g. stating it runs "after termination" or "after the tenancy ends" when the source requires multiple triggers) is materially incomplete and MUST be flagged.
6. Accuracy of every numerical value, unit, deadline, cap, and limit across all sections.
7. Any unsupported interpretations, exclusivity claims, guarantees, or overconfident conclusions.
8. Appropriate abstention when requested information is absent from the source context.
9. Clear separation between explicit contractual facts and risk observations/interpretations.

Respond with VALID JSON ONLY (no markdown prose outside JSON, no trailing text) using one of these exact schemas:

If no issues exist:
{{"verdict": "OK", "issues": []}}

If one or more issues exist:
{{
  "verdict": "NEEDS_REVISION",
  "issues": [
    {{
      "type": "<e.g. inconsistent_condition | missing_condition | unsupported_claim | overconfident_conclusion | fact_interpretation_blur | numeric_error | missing_information | incorrect_abstention | conditional_distortion | factual_error>",
      "claim": "<exact problematic claim or incomplete restatement copied from the draft>",
      "feedback": "<specific correction required>",
      "evidence_quote": "<verbatim quote copied directly from the source context supporting this issue; empty string only if the required information is completely absent from the source context>"
    }}
  ]
}}

Rules for JSON output:
- "verdict" must be exactly "OK" or "NEEDS_REVISION".
- If "verdict" is "OK", "issues" must be [].
- If "verdict" is "NEEDS_REVISION", "issues" must contain at least one issue.
- Every non-empty "evidence_quote" must appear verbatim in the Source context above."""
    raise ValueError(f"Unsupported RAG_CRITIC_VARIANT={variant!r}.")


def _normalize_for_match(text: str) -> str:
    """Normalize trivial typography/whitespace differences without weakening verbatim checks."""
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = text.replace("\u201c", '"').replace("\u201d", '"')
    text = text.replace("\u2013", "-").replace("\u2014", "-").replace("\u2011", "-")
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _strip_code_fence(raw: str) -> str:
    stripped = raw.strip()
    match = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", stripped, flags=re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    return stripped


def parse_critique_response(
    raw_text: str,
    context: str,
    variant: str = "legacy",
) -> dict[str, Any]:
    """Deterministically validate critic output without any extra LLM call.

    In ``strict_v2`` mode, malformed JSON, schema violations, contradictions,
    or unsupported evidence quotes are NEVER treated as approval; they set
    ``force_human_review=True`` and ``needs_revision=False`` so the graph
    routes safely to the human-review checkpoint.
    """
    text = raw_text if isinstance(raw_text, str) else ""

    if variant == "legacy":
        needs_revision = "NEEDS_REVISION" in text
        return {
            "critic_variant": variant,
            "parse_status": "legacy",
            "verdict": "NEEDS_REVISION" if needs_revision else "OK",
            "needs_revision": needs_revision,
            "force_human_review": False,
            "issues": [],
            "invalid_issues": [],
            "parse_errors": [],
            "raw_response": text,
        }

    if variant not in ("strict_v2", "strict_v3"):
        raise ValueError(f"Unsupported RAG_CRITIC_VARIANT={variant!r}.")

    def _invalid(status: str, errors: list[str], invalid_issues: list[dict] | None = None, issues: list[dict] | None = None) -> dict[str, Any]:
        return {
            "critic_variant": variant,
            "parse_status": status,
            "verdict": None,
            "needs_revision": False,
            "force_human_review": True,
            "issues": issues or [],
            "invalid_issues": invalid_issues or [],
            "parse_errors": errors,
            "raw_response": text,
        }

    candidate = _strip_code_fence(text)
    try:
        payload = json.loads(candidate)
    except (json.JSONDecodeError, TypeError) as exc:
        return _invalid("malformed_json", [f"Critic output is not valid JSON: {exc}"])

    if not isinstance(payload, dict):
        return _invalid("invalid_schema", ["Critic JSON root must be an object."])

    if "verdict" not in payload or "issues" not in payload:
        return _invalid("invalid_schema", ["Critic JSON must contain both 'verdict' and 'issues'."])

    verdict = payload.get("verdict")
    issues = payload.get("issues")

    if not isinstance(verdict, str) or verdict not in ALLOWED_VERDICTS:
        return _invalid("invalid_schema", [f"Invalid verdict value: {verdict!r}."])

    if not isinstance(issues, list):
        return _invalid("invalid_schema", ["'issues' must be a JSON array."])

    if verdict == "OK":
        if issues:
            return _invalid(
                "invalid_schema",
                ["Contradictory critic output: verdict is 'OK' but 'issues' is non-empty."],
            )
        return {
            "critic_variant": variant,
            "parse_status": "valid",
            "verdict": "OK",
            "needs_revision": False,
            "force_human_review": False,
            "issues": [],
            "invalid_issues": [],
            "parse_errors": [],
            "raw_response": text,
        }

    # verdict == "NEEDS_REVISION"
    if not issues:
        return _invalid(
            "invalid_schema",
            ["Contradictory critic output: verdict is 'NEEDS_REVISION' but 'issues' is empty."],
        )

    norm_context = _normalize_for_match(context)
    valid_issues: list[dict[str, str]] = []
    invalid_issues: list[dict[str, Any]] = []
    schema_errors: list[str] = []
    evidence_errors: list[str] = []

    for idx, item in enumerate(issues):
        if not isinstance(item, dict):
            schema_errors.append(f"Issue[{idx}] must be an object.")
            invalid_issues.append({"index": idx, "reason": "not_an_object", "issue": item})
            continue
        issue_type = item.get("type")
        claim = item.get("claim")
        feedback = item.get("feedback")
        evidence_quote = item.get("evidence_quote")

        if (
            not isinstance(issue_type, str) or not issue_type.strip()
            or not isinstance(claim, str) or not claim.strip()
            or not isinstance(feedback, str) or not feedback.strip()
            or not isinstance(evidence_quote, str)
        ):
            schema_errors.append(
                f"Issue[{idx}] must include non-empty string 'type', 'claim', 'feedback', and string 'evidence_quote'."
            )
            invalid_issues.append({"index": idx, "reason": "missing_or_invalid_fields", "issue": item})
            continue

        norm_type = issue_type.strip()
        norm_quote = _normalize_for_match(evidence_quote)
        if norm_quote:
            if norm_quote not in norm_context:
                evidence_errors.append(
                    f"Issue[{idx}] evidence_quote was not found in the retrieved context."
                )
                invalid_issues.append({"index": idx, "reason": "quote_not_in_context", "issue": item})
                continue
        elif norm_type.lower() not in ABSENCE_ISSUE_TYPES:
            evidence_errors.append(
                f"Issue[{idx}] has an empty evidence_quote for non-absence issue type '{norm_type}'."
            )
            invalid_issues.append({"index": idx, "reason": "missing_evidence_quote", "issue": item})
            continue

        valid_issues.append({
            "type": norm_type,
            "claim": claim.strip(),
            "feedback": feedback.strip(),
            "evidence_quote": evidence_quote.strip(),
        })

    if schema_errors:
        return _invalid(
            "invalid_schema",
            schema_errors + evidence_errors,
            invalid_issues=invalid_issues,
            issues=valid_issues,
        )

    if evidence_errors:
        return _invalid(
            "unsupported_evidence",
            evidence_errors,
            invalid_issues=invalid_issues,
            issues=valid_issues,
        )

    return {
        "critic_variant": variant,
        "parse_status": "valid",
        "verdict": "NEEDS_REVISION",
        "needs_revision": True,
        "force_human_review": False,
        "issues": valid_issues,
        "invalid_issues": [],
        "parse_errors": [],
        "raw_response": text,
    }
