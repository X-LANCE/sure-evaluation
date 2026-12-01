import json

import pytest

from sure_eval.evaluation.nodes.scoring.multiple_choice_accuracy.node import score
from sure_eval.evaluation.scripts.run import run_task


@pytest.mark.parametrize("text,expected", [
    ("B", "B"), ("work\n**B**", "B"), ("The correct answer is \\(\\boxed{B}\\).", "B"),
    ("结论\n\\[\n\\boxed{\\text{B}}\n\\]", "B"), ("答案：C", "C"),
    ("B or C", None), ("B + C = 3", None), ("B\nmore reasoning", None),
    ("Final answer: E", None), ("\\boxed{B} or \\boxed{C}", None), ("", None),
    ("### 正确答案：**B**", "B"), ("**Final answer:** $B$", "B"),
    ("最终答案是选项 \\(\\boxed{B}\\)。", "B"), ("The correct option is B.", "B"),
])
def test_formatted_choice_preserves_strict_score(text, expected):
    result = score({"choices": "ABCD", "answer": "B"}, text)
    assert result["formatted_extracted"] == expected
    assert result["formatted_correct"] == (expected == "B")
    assert result["score"] == float(text == "B")


def test_reasoning_must_finish_before_a_choice_can_score(tmp_path):
    refs, predictions = tmp_path / "refs", tmp_path / "predictions"
    answers = ["reasoning\nB", "reasoning\n</think>\n**B**"]
    with refs.open("w") as ref, predictions.open("w") as hyp:
        for i, answer in enumerate(answers):
            ref.write(json.dumps({"instance_id": str(i), "choices": "ABCD", "answer": "B"}) + "\n")
            hyp.write(json.dumps({"instance_id": str(i), "protocol": "reasoning_v1", "status": "ok",
                                  "prediction": {"text": answer}}) + "\n")
    result = run_task("text_generation", metric="multiple_choice_accuracy", ref_file=str(refs),
                      hyp_file=str(predictions), output_dir=tmp_path)
    assert result.score == 0
    assert result.details["formatted_accuracy"] == 0.5
    assert result.details["formatted_parsed"] == 1
