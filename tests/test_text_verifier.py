import json

import pytest

from sure_eval.evaluation.scripts.run import run_task


def evaluate(tmp_path, task, metric, cases):
    refs, preds = [], []
    for key, (ref, text, meta) in enumerate(cases):
        refs.append({"instance_id": str(key), **ref})
        preds.append(
            {"instance_id": str(key), "status": "ok", "prediction": {"text": text}, **meta}
        )
    for filename, rows in (("ref", refs), ("hyp", reversed(preds))):
        (tmp_path / filename).write_text(
            "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8"
        )
    report = run_task(
        task,
        metric=metric,
        ref_file=str(tmp_path / "ref"),
        hyp_file=str(tmp_path / "hyp"),
        output_dir=str(tmp_path),
    )
    saved = json.loads((tmp_path / "report.json").read_text())
    assert saved["details"] == report.details
    return report


def test_choice_outcomes_and_denominators(tmp_path):
    ref = {"answer": "B", "choices": "ABCD"}
    cases = [
        (ref, s, {}) for s in ("B", "**B**", "Final answer: A", "B or C", "E", "I need more time")
    ]
    cases.extend(
        [
            (
                ref,
                "B",
                {
                    "protocol": "reasoning_v1",
                    "usage": {"completion_tokens": 12},
                    "request": {"max_new_tokens": 12},
                },
            ),
            (ref, "", {"status": "error", "prediction": None, "error": {"code": "timeout"}}),
            (ref, "analysis</think>   ", {"protocol": "reasoning_v1"}),
        ]
    )
    report = evaluate(tmp_path, "text_generation", "multiple_choice_accuracy", cases)
    summary = report.details["verifier"]
    diags = [i["verifier"] for i in report.details["items"]]
    assert [v["outcome"] for v in diags] == [
        "strict_correct",
        "correct_with_formatting",
        "wrong_choice",
        "ambiguous_choice",
        "outside_choice_set",
        "unparsed_choice",
        "truncated",
        "inference_error",
        "empty_answer",
    ]
    assert report.score == 2 / 9
    assert summary["checks"]["choice_correct"] == {
        "pass": 2,
        "fail": 1,
        "unknown": 6,
        "assessed": 3,
        "coverage": 3 / 9,
        "pass_rate": 2 / 3,
    }
    assert diags[1]["evidence"]["final_line"] == "**B**"
    assert diags[3]["evidence"]["listed_options"] == ["B", "C"]
    assert summary["output_budget_by_outcome"]["truncated"] == {"at_budget": 1}
    assert diags[7]["evidence"]["error_code"] == "timeout"


def test_reasoning_final_line_fallback(tmp_path):
    ref = {"answer": "B", "choices": "ABCD"}
    report = evaluate(
        tmp_path,
        "text_generation",
        "multiple_choice_accuracy",
        [
            (
                ref,
                "B",
                {
                    "protocol": "reasoning_v1",
                    "usage": {"completion_tokens": 5},
                    "request": {"max_new_tokens": 12},
                },
            )
        ],
    )
    row = report.details["items"][0]
    assert row["verifier"]["outcome"] == "strict_correct"
    assert row["verifier"]["runtime"]["truncated"] is False
    assert row["verifier"]["runtime"]["at_output_budget"] is False
    assert row["verifier"]["evidence"]["extraction_method"] == "final_line"


def test_reasoning_answer_marker_and_boxed_extraction(tmp_path):
    ref = {"answer": "B", "choices": "ABCD"}
    report = evaluate(
        tmp_path,
        "text_generation",
        "multiple_choice_accuracy",
        [
            (ref, "analysis\n</think>\n\n**Answer:** B", {"protocol": "reasoning_v1"}),
            (ref, "analysis\n</think>\n\n\\boxed{B}", {"protocol": "reasoning_v1"}),
        ],
    )
    items = [i["verifier"] for i in report.details["items"]]
    assert [i["outcome"] for i in items] == ["strict_correct", "strict_correct"]
    assert [i["evidence"]["extraction_method"] for i in items] == ["answer_marker", "boxed"]


def test_numeric_arithmetic_and_answer_are_independent(tmp_path):
    cases = [
        ({"answer": "4"}, text, {})
        for text in [
            "2 + 2 = 5\n#### 4",
            "<<0.1+0.2=0.3>>\n#### 5",
            "4",
            "1/0=0\nword",
            "1+2*3=7\n#### 4",
        ]
    ]
    report = evaluate(tmp_path, "text_generation", "numeric_exact_match", cases)
    items = [i["verifier"] for i in report.details["items"]]
    assert [i["checks"]["all_checked_equalities_hold"] for i in items] == [
        False,
        True,
        None,
        False,
        True,
    ]
    assert [i["outcome"] for i in items[:4]] == [
        "correct_number",
        "wrong_number",
        "correct_number",
        "unparsed_number",
    ]
    assert items[0]["evidence"]["arithmetic_steps"] == [
        {"equation": "2 + 2 = 5", "exact_equality": False}
    ]


def test_classification_uses_per_sample_inventory(tmp_path):
    ref = {"label": "City", "all_classes": ["City", "Town"], "subject": "demo"}
    cases = [(ref, s, {}) for s in ("label: CITY", "Town", "Country")]
    cases.append(({"label": "City"}, "Town", {}))
    report = evaluate(tmp_path, "text_classification", "accuracy", cases)
    assert list(report.details["verifier"]["outcomes"]) == [
        "correct_label",
        "wrong_valid_label",
        "outside_label_set",
        "label_mismatch_inventory_unknown",
    ]
    assert report.details["items"][-1]["verifier"]["checks"]["label_in_set"] is None
    assert report.details["verifier"]["label_confusions"] == [
        {"subject": "demo", "gold": "city", "predicted": "town", "count": 1}
    ]


def test_qa_alias_and_retrieval_evidence(tmp_path):
    cases = [({"answers": ["pig", "Pigs", "🐖"]}, s, {}) for s in ("Pigs!", "a swine", "...")]
    qa = evaluate(tmp_path, "text_qa", "exact_match", cases)
    assert qa.details["items"][0]["verifier"]["evidence"]["matched_aliases"] == ["Pigs"]
    assert list(qa.details["verifier"]["outcomes"]) == [
        "alias_matched",
        "no_reference_match",
        "empty_normalized_answer",
    ]
    retrieval = evaluate(
        tmp_path,
        "text_generation",
        "paragraph_retrieval",
        [({"answers": ["Paragraph 2", "Paragraph 3"]}, s, {}) for s in ("2 2 9", "5", "none", "3")],
    )
    assert list(retrieval.details["verifier"]["outcomes"]) == [
        "mixed_numbers",
        "wrong_paragraph",
        "no_paragraph_number",
        "only_target_number",
    ]
    assert retrieval.details["items"][0]["score"] == 2 / 3


def test_high_overlap_and_contradiction_fixture(tmp_path):
    report = evaluate(
        tmp_path,
        "text_summarization",
        "rouge_l",
        [
            (
                {"summary": "The committee did not approve the budget."},
                "The committee did approve the budget.",
                {},
            )
        ],
    )
    row = report.details["items"][0]
    assert row["score"] > 0.9
    assert row["verifier"]["evidence"]["factual_support"] == "unassessed"
    assert row["verifier"]["evidence"]["rouge_l_precision"] == 1


def test_ifeval_constraint_ids_and_parameters(tmp_path):
    pytest.importorskip("instruction_following_eval.evaluation_lib")
    report = evaluate(
        tmp_path,
        "text_generation",
        "ifeval_strict",
        [
            (
                {
                    "key": 1,
                    "prompt": "Avoid commas.",
                    "instruction_id_list": ["punctuation:no_comma"],
                    "kwargs": [{}],
                },
                "Hi, there",
                {},
            )
        ],
    )
    assert report.details["verifier"]["by_instruction"]["punctuation:no_comma"] == {
        "total": 1,
        "assessed": 1,
        "unknown": 0,
        "strict_pass": 0,
        "loose_pass": 0,
    }
    assert report.details["items"][0]["verifier"]["evidence"]["constraints"][0]["kwargs"] == {}


def test_ifeval_keeps_literal_count_separate_from_official_result(tmp_path):
    pytest.importorskip("instruction_following_eval.evaluation_lib")
    kwargs = {"letter": "#", "let_relation": "at least", "let_frequency": 2}
    report = evaluate(
        tmp_path,
        "text_generation",
        "ifeval_strict",
        [
            (
                {
                    "key": 1,
                    "prompt": "Use # at least twice.",
                    "instruction_id_list": ["keywords:letter_frequency"],
                    "kwargs": [kwargs],
                },
                "##",
                {},
            )
        ],
    )
    row = report.details["items"][0]
    constraint = row["verifier"]["evidence"]["constraints"][0]
    assert constraint["literal_count"] == 2
    assert constraint["literal_frequency_met"] is True
    assert constraint["official_random_letter_fallback"] is True
    assert constraint["strict"] is False
    assert row["score"] == 0


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (r"Revenue: \(1,200 \times (2 + .5) = 3,000\)", True),
        (r"\[\frac{1}{2} + 0.25 = .75\]", True),
        ("4 × 6 = 20 + 4 = 25", False),
        ("1/3 = 0.33", False),
        ("<<0.01-0.02=-0.01>>", True),
        ("1/0 + (2)(3) = 9", None),
        ("1,20 + 4 = 124", None),
        ("- 48 ÷ 12 = 4", None),
        ("20% + 5 = 25", None),
        ("3 miles + 2 minutes = 5", None),
        ("2**3 = 8", None),
        ("1//2 = 0", None),
        ("1/0 = 0", False),
        ("9999999999999999999 + 1 = 2", None),
    ],
)
def test_arithmetic_support_boundaries(expression, expected):
    from sure_eval.evaluation.arithmetic_evidence import arithmetic_steps

    steps = arithmetic_steps(expression)
    if expected is None:
        assert steps == []
    else:
        assert len(steps) == 1 and steps[0]["exact_equality"] is expected


def test_source_numeral_evidence_and_abstentions(tmp_path):
    source = "In 2020 the count reached 1500."
    ref = {"summary": "The count was 1500 in 2020.", "source_text": source}
    rows = [
        (ref, "1500 in 2020", {}),
        (ref, "150 in 2020", {}),
        (ref, "Nobody came", {}),
        ({"summary": "1500"}, "1500", {}),
        (ref, "", {}),
    ]
    result = evaluate(tmp_path, "text_summarization", "rouge_l", rows)
    items = [r["verifier"] for r in result.details["items"]]
    assert [v["checks"]["answer_numerals_in_source"] for v in items] == [
        True,
        False,
        None,
        None,
        None,
    ]
    assert [v["checks"]["reference_numerals_repeated"] for v in items] == [
        True,
        False,
        False,
        True,
        None,
    ]
    assert items[1]["evidence"]["missing_reference_numerals"] == ["1500"]
    assert items[1]["evidence"]["numeral_mentions"] == [
        {"text": "150", "answer_offset": 0, "source_offset": None},
        {"text": "2020", "answer_offset": 7, "source_offset": source.index("2020")},
    ]
    assert all(v["evidence"]["factual_support"] == "unassessed" for v in items)


def test_ifeval_randomness_is_report_local(tmp_path):
    import random
    from concurrent.futures import ThreadPoolExecutor

    pytest.importorskip("instruction_following_eval.evaluation_lib")
    kw = {"letter": "!", "let_relation": "at least", "let_frequency": 1}
    case = (
        {
            "key": 10,
            "prompt": "Use an exclamation mark.",
            "instruction_id_list": ["keywords:letter_frequency"],
            "kwargs": [kw],
        },
        "abcdefghi!",
        {},
    )
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    state = random.getstate()
    with ThreadPoolExecutor(max_workers=2) as pool:
        reports = list(
            pool.map(
                lambda dest: evaluate(dest, "text_generation", "ifeval_strict", [case] * 5), [a, b]
            )
        )
    assert reports[0].details == reports[1].details
    assert random.getstate() == state
