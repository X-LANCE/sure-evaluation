"""Supplementary diagnostics for v1 text metrics, computed from the scorer's own evidence."""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from .answer_extraction import extract_final_answer
from .arithmetic_evidence import arithmetic_steps
from .text_samples import is_truncated_finish_reason
from .text_sources import upstream_sources


def read_rows(path):
    rows = {}
    with Path(path).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            key = row["instance_id"]
            if not isinstance(key, str) or not key or key in rows:
                raise ValueError(f"Invalid or duplicate instance ID: {key}")
            rows[key] = row
    return rows


_SHORT_ANSWER_METRICS = {"accuracy", "exact_match", "multiple_choice_accuracy", "numeric_exact_match"}


def _answer(row, metric):
    if row["status"] == "error":
        return "inference_error", "", None
    if row["status"] != "ok":
        raise ValueError(f"Unknown prediction status: {row['instance_id']}")
    raw = row["prediction"]["text"]
    if row.get("protocol") == "reasoning_v1":
        if metric in _SHORT_ANSWER_METRICS:
            closed = "</think>" in raw
            region = raw.rsplit("</think>", 1)[-1].strip() if closed else raw
            if not region.strip():
                return "empty_answer", "", ("think_tag" if closed else None)
            answer, method = extract_final_answer(region)
            if answer:
                return "present", answer, method
            return "unparseable_reasoning", "", method
        region = raw.rsplit("</think>", 1)[-1].strip() if "</think>" in raw else raw.strip()
        method = "think_tag" if "</think>" in raw else "full_reasoning"
        return ("present" if region else "empty_answer"), region, method
    text = raw.rsplit("</think>", 1)[-1].strip()
    return ("present" if text else "empty_answer"), text, "raw"


def _finish_reason(row):
    prediction = row.get("prediction")
    if isinstance(prediction, dict):
        value = prediction.get("finish_reason")
        if isinstance(value, str) and value.strip():
            return value.strip()
    value = row.get("finish_reason")
    if isinstance(value, str) and value.strip():
        return value.strip()
    runtime = row.get("runtime")
    if isinstance(runtime, dict):
        value = runtime.get("finish_reason")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


_SCORE_KEYS = ("score", "rouge_l_f1", "loose")
_BOOL_KEYS = ("correct", "formatted_correct")
_CHECK_LIST_KEYS = ("strict_checks", "loose_checks")


def _invalidate_score(item):
    for key in _SCORE_KEYS:
        if key in item and isinstance(item[key], (int, float)):
            item[key] = 0.0
    for key in _BOOL_KEYS:
        if key in item and isinstance(item[key], bool):
            item[key] = False
    for key in _CHECK_LIST_KEYS:
        value = item.get(key)
        if isinstance(value, list):
            item[key] = [False] * len(value)
    return item


def _choice(ref, text, item):
    parsed = item["formatted_extracted"] is not None
    strict = item["extracted"] is not None
    correct = item["formatted_correct"]
    candidates = []
    if not parsed:
        outcome = "unparsed_choice"
        last = text.splitlines()[-1].strip() if text else ""
        # A whole final line listing alternatives is stronger evidence than
        # isolated capital letters somewhere in an explanation.
        if re.fullmatch(r"[A-Z](?:\s*(?:or|或|/|,|，)\s*[A-Z])+", last):
            candidates = list(dict.fromkeys(re.findall(r"[A-Z]", last)))
            if len(candidates) > 1 and all(letter in ref["choices"] for letter in candidates):
                outcome = "ambiguous_choice"
        elif re.fullmatch(r"[A-Z]", last) and last not in ref["choices"]:
            outcome = "outside_choice_set"
    elif not correct:
        outcome = "wrong_choice"
    else:
        outcome = "strict_correct" if strict else "correct_with_formatting"
    return (
        outcome,
        {
            "strict_format": strict,
            "choice_extracted": parsed,
            "choice_correct": correct if parsed else None,
        },
        {"allowed_choices": ref["choices"], "listed_options": candidates},
    )


def _numeric(ref, text, item):
    parsed = item["extracted"] is not None
    steps = arithmetic_steps(text)
    outcome = (
        "unparsed_number"
        if not parsed
        else ("correct_number" if item["correct"] else "wrong_number")
    )
    checked = [step["exact_equality"] for step in steps]
    return (
        outcome,
        {
            "number_extracted": parsed,
            "number_correct": item["correct"] if parsed else None,
            "all_checked_equalities_hold": all(checked) if checked else None,
        },
        {"arithmetic_steps": steps, "derivation_validity": "unassessed"},
    )


def _retrieval(ref, text, item):
    mentioned = item["extracted"]
    hits = max((mentioned.count(gold) for gold in item["gold"]), default=0)
    if not mentioned:
        outcome = "no_paragraph_number"
    elif not hits:
        outcome = "wrong_paragraph"
    else:
        outcome = "only_target_number" if hits == len(mentioned) else "mixed_numbers"
    return (
        outcome,
        {"number_extracted": bool(mentioned), "target_mentioned": bool(hits)},
        {"best_gold_matches": hits, "number_mentions": len(mentioned)},
    )


def _classification(ref, text, item):
    extracted = item["extracted"]
    labels = ref.get("all_classes")
    valid = None
    if labels is not None:
        if not isinstance(labels, list) or not all(
            isinstance(v, str) and v.strip() for v in labels
        ):
            raise ValueError("all_classes must list nonempty label strings")
        allowed = {v.strip().casefold() for v in labels}
        if item["gold"] not in allowed:
            raise ValueError("Reference label missing from all_classes")
        valid = extracted in allowed
    if item["score"]:
        valid = True
        outcome = "correct_label"
    elif valid is None:
        outcome = "label_mismatch_inventory_unknown"
    else:
        outcome = "wrong_valid_label" if valid else "outside_label_set"
    return (
        outcome,
        {"label_in_set": valid, "label_correct": bool(item["score"])},
        {"subject": ref.get("subject")},
    )


def _qa(ref, text, item):
    from .nodes.scoring.text_qa.node import normalize

    extracted = item["extracted"]
    aliases = ref.get("answers", [ref.get("answer")])
    matched = [a for a in aliases if extracted and normalize(a) == extracted]
    outcome = "alias_matched" if matched else "no_reference_match"
    if not extracted:
        outcome = "empty_normalized_answer"
    return (
        outcome,
        {"normalized_answer_present": bool(extracted), "alias_matched": bool(matched)},
        {"matched_aliases": matched, "semantic_equivalence": "unassessed"},
    )


def _instructions(ref, text, item):
    strict = item["strict_checks"]
    loose = item["loose_checks"]
    constraints = [
        {"id": key, "kwargs": kwargs, "strict": strict_ok, "loose": loose_ok}
        for key, kwargs, strict_ok, loose_ok in zip(
            item["instruction_ids"], ref["kwargs"], strict, loose, strict=True
        )
    ]
    for constraint in constraints:
        kw = constraint["kwargs"]
        if constraint["id"] == "keywords:letter_frequency":
            letter = kw.get("letter")
            if isinstance(letter, str) and len(letter) == 1:
                count = text.lower().count(letter.lower())
                constraint["literal_count"] = count
                constraint["official_random_letter_fallback"] = not ("a" <= letter.lower() <= "z")
                threshold, relation = kw.get("let_frequency"), kw.get("let_relation")
                if (
                    type(threshold) is int
                    and threshold >= 0
                    and relation in {"less than", "at least"}
                ):
                    constraint["literal_frequency_met"] = (
                        count < threshold if relation == "less than" else count >= threshold
                    )
    if all(strict):
        outcome = "all_strict"
    elif all(loose):
        outcome = "all_loose_only"
    else:
        outcome = "partial_strict" if any(strict) else "no_strict_constraints_met"
    return (
        outcome,
        {"all_strict": all(strict), "all_loose": all(loose)},
        {"constraints": constraints},
    )


_NUMERAL = re.compile(r"[0-9]+(?:[.,][0-9]+)*")


def _numerals(value):
    positions = {}
    for match in _NUMERAL.finditer(value):
        positions.setdefault(match[0], match.start())
    return positions


def _summary(ref, text, item):
    n, m, lcs = item["prediction_tokens"], item["reference_tokens"], item["lcs"]
    source = ref.get("source_text")
    available = isinstance(source, str) and bool(source.strip())
    predicted = _numerals(text)
    reference = _numerals(str(ref.get("summary", "")))
    source_positions = _numerals(source) if available and predicted else {}
    mentions = [
        {"text": num, "answer_offset": pos, "source_offset": source_positions.get(num)}
        for num, pos in predicted.items()
    ]
    missing = [num for num in reference if num not in predicted]
    return (
        ("lexical_overlap" if lcs else "no_lexical_overlap"),
        {
            "reference_token_overlap": bool(lcs) if m else None,
            "answer_numerals_in_source": all(num in source_positions for num in predicted)
            if predicted and available
            else None,
            "reference_numerals_repeated": not missing if reference else None,
        },
        {
            "rouge_l_precision": lcs / n if n else 0.0,
            "rouge_l_recall": lcs / m if m else 0.0,
            "factual_support": "unassessed",
            "key_fact_coverage": "unassessed",
            "source_text_available": available,
            "numeral_mentions": mentions,
            "missing_reference_numerals": missing,
        },
    )


_DIAGNOSE = {
    "multiple_choice_accuracy": _choice,
    "numeric_exact_match": _numeric,
    "ifeval_strict": _instructions,
    "paragraph_retrieval": _retrieval,
    "accuracy": _classification,
    "exact_match": _qa,
    "rouge_l": _summary,
}

# Maps text-only outcomes onto the vision chain's shared ``reason`` vocabulary so a
# downstream dashboard can compare the two chains on common failure modes. Text-only
# outcomes (instructions, retrieval, summarization, ...) fall back to the outcome name.
_REASON_BY_OUTCOME = {
    "strict_correct": "choice_match",
    "correct_with_formatting": "choice_match",
    "wrong_choice": "choice_mismatch",
    "outside_choice_set": "choice_mismatch",
    "ambiguous_choice": "ambiguous_choice",
    "unparsed_choice": "invalid_answer",
    "empty_answer": "invalid_answer",
    "unparseable_reasoning": "invalid_answer",
    "correct_number": "numeric_match",
    "wrong_number": "numeric_mismatch",
    "unparsed_number": "invalid_answer",
    "truncated": "truncated_response",
    "inference_error": "inference_error",
}


def scored_items(ref_file, hyp_file, metric, scorer):
    refs, hyps = read_rows(ref_file), read_rows(hyp_file)
    if not refs or refs.keys() != hyps.keys():
        raise ValueError("Reference and prediction ID sets must match and be nonempty")
    items = []
    for key, ref in refs.items():
        row = hyps[key]
        usage, request = row.get("usage") or {}, row.get("request") or {}
        used, budget = usage.get("completion_tokens"), request.get("max_new_tokens")
        at_budget = None
        if type(used) is int and type(budget) is int and 0 <= used <= budget and budget > 0:
            at_budget = used == budget
        finish_reason = _finish_reason(row)
        truncated = is_truncated_finish_reason(finish_reason) or at_budget is True
        state, text, method = _answer(row, metric)
        item = scorer(ref, text)
        outcome, checks, evidence = _DIAGNOSE[metric](ref, text, item)
        # Precedence: inference_error > truncated > other non-present states.
        if state == "inference_error":
            outcome = "inference_error"
            checks = dict.fromkeys(checks)
            _invalidate_score(item)
        elif truncated:
            outcome = "truncated"
            checks = dict.fromkeys(checks)
            _invalidate_score(item)
        elif state != "present":
            outcome = state
            checks = dict.fromkeys(checks)
        reason = _REASON_BY_OUTCOME.get(outcome, outcome)
        diagnostic = {
            "reason": reason,
            "outcome": outcome,
            "checks": {"answer_present": state == "present" and not truncated, **checks},
            "evidence": {
                "final_line": text.splitlines()[-1] if text else None,
                "extraction_method": method,
                **evidence,
            },
            "runtime": {
                "finish_reason": finish_reason or None,
                "truncated": truncated,
                "at_output_budget": at_budget,
                "input_truncated": (row.get("runtime") or {}).get("input_truncated"),
            },
        }
        if state == "inference_error":
            diagnostic["evidence"]["error_code"] = (row.get("error") or {}).get("code")
        items.append({"instance_id": key, "metric": metric, **item, "verifier": diagnostic})
    return items


def verifier_summary(items):
    metric = items[0].get("metric") if items else ""
    outcomes = Counter()
    dimensions = defaultdict(Counter)
    by_instruction = defaultdict(Counter)
    confusion = Counter()
    budget_by_outcome = defaultdict(Counter)
    for item in items:
        verifier = item["verifier"]
        outcome = verifier["outcome"]
        outcomes[outcome] += 1
        at_budget = verifier["runtime"]["at_output_budget"]
        budget_by_outcome[outcome][
            {True: "at_budget", False: "below_budget", None: "unknown"}[at_budget]
        ] += 1
        for name, value in verifier["checks"].items():
            dimensions[name][{True: "pass", False: "fail", None: "unknown"}[value]] += 1
        for c in verifier["evidence"].get("constraints", []):
            counts = by_instruction[c["id"]]
            counts["total"] += 1
            counts["assessed"] += int(verifier["checks"]["answer_present"])
            counts["unknown"] += int(not verifier["checks"]["answer_present"])
            counts["strict_pass"] += int(c["strict"])
            counts["loose_pass"] += int(c["loose"])
        if outcome == "wrong_valid_label":
            confusion[(verifier["evidence"]["subject"], item["gold"], item["extracted"])] += 1
    result = {
        "schema": "sure.text_verifier.v1",
        "revision": "1.3",
        "total": len(items),
        "outcomes": dict(outcomes),
        "checks": {},
    }
    for name, counts in dimensions.items():
        assessed = counts["pass"] + counts["fail"]
        result["checks"][name] = {
            "pass": counts["pass"],
            "fail": counts["fail"],
            "unknown": counts["unknown"],
            "assessed": assessed,
            "coverage": assessed / len(items),
            "pass_rate": counts["pass"] / assessed if assessed else None,
        }
    result["output_budget_by_outcome"] = dict(budget_by_outcome)
    if by_instruction:
        result["by_instruction"] = dict(by_instruction)
    if confusion:
        result["label_confusions"] = [
            {"subject": s, "gold": g, "predicted": p, "count": n}
            for (s, g, p), n in confusion.most_common()
        ]
    if metric:
        result["upstream_sources"] = upstream_sources(metric)
    return result
