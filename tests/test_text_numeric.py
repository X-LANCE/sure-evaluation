import json

import pytest

from sure_eval.evaluation.scripts.run import describe_pipeline, run_task
from sure_eval.evaluation.nodes.scoring.numeric_exact_match.node import read_rows


def test_numeric_route_and_alignment(tmp_path):
    refs, hyps = tmp_path / "refs", tmp_path / "hyps"
    refs.write_text('{"instance_id":"a","answer":"1000"}\n{"instance_id":"b","answer":"2"}\n')
    rows = [{"instance_id": "b", "status": "ok", "prediction": {"text": "2 + 2 = 4"}},
            {"instance_id": "a", "status": "ok", "prediction": {"text": "reasoning\n#### 1,000.0"}}]
    hyps.write_text("".join(json.dumps(row) + "\n" for row in rows))
    report = run_task("text_generation", ref_file=str(refs), hyp_file=str(hyps), output_dir=str(tmp_path))
    assert report.pipeline_id == describe_pipeline("text_generation").pipeline_id
    assert report.score == 0.5
    assert [r["extracted"] for r in report.details["items"]] == ["1000.0", None]
    with hyps.open("a") as output:
        output.write(json.dumps(rows[0]) + "\n")
    with pytest.raises(ValueError, match="duplicate"):
        run_task("text_generation", ref_file=str(refs), hyp_file=str(hyps), output_dir=str(tmp_path))


def test_unclosed_reasoning_final_line_number_is_extracted(tmp_path):
    refs, hyps = tmp_path / "refs", tmp_path / "hyps"
    refs.write_text('{"instance_id":"a","answer":"2"}\n')
    row = {"instance_id": "a", "status": "ok", "protocol": "reasoning_v1",
           "prediction": {"text": "Checking intermediate values\n2"}}
    hyps.write_text(json.dumps(row) + "\n")
    report = run_task("text_generation", ref_file=str(refs), hyp_file=str(hyps), output_dir=str(tmp_path))
    assert report.score == 1
    assert report.details["items"][0]["extracted"] == "2"


@pytest.mark.parametrize("separator", ["\u0085", "\u2028", "\u2029"])
def test_jsonl_content_u0085_is_not_record_separator(tmp_path, separator):
    path = tmp_path / "rows.jsonl"
    content = json.dumps({"instance_id": "a", "answer": "1", "text": f"before{separator}after"},
                         ensure_ascii=False) + "\n"
    assert separator in content
    path.write_text(content, encoding="utf-8")

    rows = read_rows(path)

    assert list(rows) == ["a"]
    assert rows["a"]["text"] == f"before{separator}after"
