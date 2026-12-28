"""Contract, truncation and profile tests for the text scoring chain."""

import json

import pytest

from sure_eval.evaluation.scripts.run import run_task
from sure_eval.evaluation.text_profiles import validate_text_profile
from sure_eval.evaluation.text_samples import (
    TextPrediction,
    TextSample,
    TextSampleJsonlError,
    align_text_predictions,
    is_truncated_finish_reason,
    read_text_predictions_jsonl,
    read_text_samples_jsonl,
)


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _score_numeric(tmp_path, text, answer="4", **pred_extra):
    refs = [{"instance_id": "0", "answer": answer}]
    preds = [{"instance_id": "0", "status": "ok", "prediction": {"text": text}, **pred_extra}]
    _write(tmp_path / "ref", refs)
    _write(tmp_path / "hyp", preds)
    return run_task(
        "text_generation",
        metric="numeric_exact_match",
        ref_file=str(tmp_path / "ref"),
        hyp_file=str(tmp_path / "hyp"),
        output_dir=str(tmp_path),
    )


def test_sample_contract_rejects_duplicate_and_bad_task(tmp_path):
    p = tmp_path / "samples.jsonl"
    _write(p, [
        {"instance_id": "a", "task": "text_qa", "answer": "x"},
        {"instance_id": "a", "task": "text_qa", "answer": "y"},
    ])
    with pytest.raises(TextSampleJsonlError, match="duplicate instance_id"):
        read_text_samples_jsonl(p)

    _write(p, [{"instance_id": "a", "task": "bogus", "answer": "x"}])
    with pytest.raises(TextSampleJsonlError, match="task must be one of"):
        read_text_samples_jsonl(p)


def test_sample_contract_requires_reference(tmp_path):
    p = tmp_path / "samples.jsonl"
    _write(p, [{"instance_id": "a", "task": "text_qa"}])
    with pytest.raises(TextSampleJsonlError, match="reference field"):
        read_text_samples_jsonl(p)
    samples = read_text_samples_jsonl(p, require_reference=False)
    assert samples[0].instance_id == "a"
    assert samples[0].dataset == "" and samples[0].split == ""


def test_sample_contract_reads_provenance_fields(tmp_path):
    p = tmp_path / "samples.jsonl"
    _write(p, [{"instance_id": "a", "task": "text_generation", "answer": "4",
                "dataset": "GSM8K", "split": "test"}])
    sample = read_text_samples_jsonl(p)[0]
    assert sample.dataset == "GSM8K"
    assert sample.split == "test"


def test_prediction_contract_reads_finish_reason(tmp_path):
    p = tmp_path / "pred.jsonl"
    _write(p, [{
        "instance_id": "a",
        "status": "ok",
        "prediction": {"text": "4", "finish_reason": "length"},
        "usage": {"completion_tokens": 10},
    }])
    (pred,) = read_text_predictions_jsonl(p)
    assert pred.finish_reason == "length"
    assert pred.text == "4"


def test_prediction_contract_rejects_bad_status_and_text(tmp_path):
    p = tmp_path / "pred.jsonl"
    _write(p, [{"instance_id": "a", "status": "ok", "prediction": {"text": 4}}])
    with pytest.raises(TextSampleJsonlError, match="prediction.text"):
        read_text_predictions_jsonl(p)

    _write(p, [{"instance_id": "a", "status": "weird", "prediction": {"text": "4"}}])
    with pytest.raises(TextSampleJsonlError, match="status must be"):
        read_text_predictions_jsonl(p)


def test_align_rejects_missing_and_extra():
    samples = [TextSample(instance_id="1", task="text_qa", answer="x")]
    preds = [TextPrediction(instance_id="2", text="x")]
    with pytest.raises(TextSampleJsonlError, match="prediction/sample key mismatch"):
        align_text_predictions(samples, preds)


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("length", True),
        ("max_tokens", True),
        ("max_new_tokens", True),
        ("token_limit", True),
        ("truncated", True),
        ("stop", False),
        ("", False),
        (None, False),
    ],
)
def test_is_truncated_finish_reason(reason, expected):
    assert is_truncated_finish_reason(reason) is expected


def test_truncated_finish_reason_is_judged_wrong(tmp_path):
    report = _score_numeric(tmp_path, "4", finish_reason="length")
    row = report.details["items"][0]
    assert row["correct"] is False
    assert row["verifier"]["outcome"] == "truncated"
    assert row["verifier"]["runtime"]["finish_reason"] == "length"
    assert row["verifier"]["runtime"]["truncated"] is True
    assert row["verifier"]["checks"]["answer_present"] is False
    assert report.score == 0.0


def test_at_output_budget_is_judged_truncated(tmp_path):
    report = _score_numeric(
        tmp_path,
        "4",
        usage={"completion_tokens": 12},
        request={"max_new_tokens": 12},
    )
    row = report.details["items"][0]
    assert row["verifier"]["outcome"] == "truncated"
    assert row["verifier"]["runtime"]["at_output_budget"] is True
    assert row["verifier"]["runtime"]["finish_reason"] is None
    assert row["correct"] is False


@pytest.mark.parametrize("text", [r"\boxed{4}"])
def test_numeric_unsupported_notation_is_unparsed(tmp_path, text):
    report = _score_numeric(tmp_path, text)
    row = report.details["items"][0]
    assert row["correct"] is False
    assert row["extracted"] is None
    assert row["verifier"]["outcome"] == "unparsed_number"


@pytest.mark.parametrize(
    ("text", "answer", "expected"),
    [
        ("20%", "0.2", "0.2"),
        ("1e3", "1000", "1E+3"),
        (r"\frac{3}{4}", "0.75", "0.75"),
        (r"2\times10^{3}", "2000", "2000"),
    ],
)
def test_numeric_extended_notation_parses(tmp_path, text, answer, expected):
    report = _score_numeric(tmp_path, text, answer=answer)
    row = report.details["items"][0]
    assert row["correct"] is True
    assert row["extracted"] == expected
    assert row["verifier"]["outcome"] == "correct_number"


def test_numeric_thousands_separator_parses(tmp_path):
    report = _score_numeric(tmp_path, "1,200.5", answer="1200.5")
    row = report.details["items"][0]
    assert row["correct"] is True
    assert row["extracted"] == "1200.5"
    assert row["verifier"]["outcome"] == "correct_number"


def test_profile_rejects_wrong_total(tmp_path):
    samples = [
        TextSample(instance_id=str(i), task="text_generation", answer="4",
                   dataset="GSM8K", split="test")
        for i in range(10)
    ]
    result = validate_text_profile("numeric_exact_match", samples)
    assert result["complete"] is False
    assert any("sample count mismatch" in issue for issue in result["issues"])


def test_profile_accepts_canonical_total():
    samples = [
        TextSample(instance_id=str(i), task="text_generation", answer="4",
                   dataset="GSM8K", split="test")
        for i in range(1319)
    ]
    result = validate_text_profile("numeric_exact_match", samples)
    assert result["complete"] is True
    assert result["actual"]["total"] == 1319


def test_summary_carries_upstream_sources(tmp_path):
    report = _score_numeric(tmp_path, "4")
    sources = report.details["verifier"]["upstream_sources"]
    assert sources["numeric_exact_match"]["dataset"] == "GSM8K"
    assert sources["numeric_exact_match"]["source_url"].startswith("https://")
