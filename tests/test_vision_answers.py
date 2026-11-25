from decimal import Decimal

import pytest

from sure_eval.evaluation.vision_answers import (
    extract_vision_answer,
    numeric_equal,
    score_vision_response,
)
from sure_eval.evaluation.vision_samples import VisionSample


def _sample(task_type, *, choices=(), answer="", metadata=None):
    return VisionSample(
        sample_id="sample-1",
        dataset="test",
        split="test",
        question="question",
        images=(),
        task_type=task_type,
        choices=tuple(choices),
        answer=answer,
        metadata=metadata or {},
    )


def test_multiple_choice_extracts_letter_and_choice_text() -> None:
    sample = _sample("multiple_choice", choices=("red", "blue", "green"), answer="B")

    letter = extract_vision_answer(sample, "The answer is (B) because...")
    text = extract_vision_answer(sample, "green")

    assert letter.option_letters == ("B",)
    assert text.option_letters == ("C",)
    assert score_vision_response(sample, "Option B").correct


def test_choice_text_starting_with_letter_is_not_misread_as_a_letter() -> None:
    sample = _sample(
        "multiple_choice",
        choices=("a polynomial", "a trigonometric function", "an exponential function", "a logarithmic function"),
        answer="a logarithmic function",
    )

    result = score_vision_response(sample, "a logarithmic function")

    assert result.correct is True


def test_multiple_choice_duplicate_text_keeps_all_equivalent_indices() -> None:
    sample = _sample(
        "multiple_choice",
        choices=("9", "12", "18", "18"),
        answer="18",
        metadata={"answer_choice_indices": [2, 3]},
    )

    result = score_vision_response(sample, "18")

    assert result.correct is True
    assert result.prediction.option_indices == (2, 3)


@pytest.mark.parametrize("answer", ["A", "B", "C", "D"])
@pytest.mark.parametrize(
    "response",
    [
        "The answer is A. The answer is B. The answer is C. The answer is D.",
        "red blue green yellow",
    ],
)
def test_multiple_choice_ambiguous_response_never_earns_credit(answer, response) -> None:
    sample = _sample(
        "multiple_choice", choices=("red", "blue", "green", "yellow"), answer=answer
    )

    result = score_vision_response(sample, response)

    assert result.prediction.ambiguous is True
    assert result.correct is False
    assert result.reason == "ambiguous_choice"


def test_repeated_same_option_is_unambiguous() -> None:
    sample = _sample("multiple_choice", choices=("red", "blue"), answer="B")

    result = score_vision_response(sample, "Option B. The answer is B.")

    assert result.correct is True
    assert result.prediction.ambiguous is False


def test_yes_no_and_numeric_extraction() -> None:
    yes_no = _sample("yes_no", answer="No")
    numeric = _sample("numeric", answer="1.20")

    assert score_vision_response(yes_no, "No, the object is absent").correct
    assert score_vision_response(numeric, "The final answer is 1.2").correct
    assert numeric_equal(Decimal("1.20"), Decimal("1.21"), absolute_tolerance="0.01")
    assert score_vision_response(_sample("numeric", answer="0.5"), "The answer is .5").correct


def test_free_form_uses_all_reference_answers() -> None:
    sample = _sample(
        "free_form",
        answer="University of California",
        metadata={"reference_answers": ["University of California", "UC"]},
    )

    result = score_vision_response(sample, "UC")

    assert result.correct is True
