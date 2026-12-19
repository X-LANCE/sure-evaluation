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


def test_multiple_choice_marker_does_not_treat_article_a_as_option_letter() -> None:
    sample = _sample(
        "multiple_choice",
        choices=(
            "a polynomial",
            "a trigonometric function",
            "an exponential function",
            "a logarithmic function",
        ),
        answer="a logarithmic function",
    )

    result = score_vision_response(sample, "The answer is a logarithmic function.")

    assert result.correct is True
    assert result.prediction.option_indices == (3,)


def test_multiple_choice_numeric_label_rejects_decimal_text() -> None:
    sample = _sample(
        "multiple_choice",
        choices=("red", "blue", "green", "yellow"),
        answer="red",
    )

    result = score_vision_response(sample, "1.5")

    assert result.correct is False
    assert result.prediction.valid is False
    assert result.prediction.extraction_method == "unresolved"


def test_multiple_choice_substring_requires_boundaries_and_prefers_marked_answer() -> None:
    animal = _sample("multiple_choice", choices=("cat", "dog"), answer="cat")
    number = _sample("multiple_choice", choices=("1", "2", "3"), answer="1")
    color = _sample("multiple_choice", choices=("red", "blue"), answer="red")

    embedded_word = score_vision_response(animal, "This category is not relevant.")
    embedded_number = score_vision_response(number, "The result is 10.")
    marked = score_vision_response(
        color, "The answer is red because blue is slower."
    )

    assert embedded_word.correct is False
    assert embedded_word.prediction.valid is False
    assert embedded_number.correct is False
    assert embedded_number.prediction.valid is False
    assert marked.correct is True
    assert marked.prediction.option_indices == (0,)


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


def test_multiple_choice_numeric_label_does_not_match_numeric_choice_text() -> None:
    sample = _sample(
        "multiple_choice",
        choices=("0.3", "0.8", "1", "0.5"),
        answer="A",
    )

    result = score_vision_response(sample, "1. 0.3")

    assert result.correct is True
    assert result.prediction.option_indices == (0,)
    assert result.prediction.extraction_method == "option_number"


def test_multiple_choice_substring_ignores_shorter_nested_option_text() -> None:
    molecule = _sample(
        "multiple_choice",
        choices=("H4", "P2H4", "H3", "PH3"),
        answer="D",
    )
    comparison = _sample(
        "multiple_choice",
        choices=("same", "Not the same", "Can't judge"),
        answer="B",
    )

    molecule_result = score_vision_response(molecule, "The answer is PH3.")
    comparison_result = score_vision_response(comparison, "The option is Not the same.")

    assert molecule_result.correct is True
    assert molecule_result.prediction.option_indices == (3,)
    assert molecule_result.prediction.ambiguous is False
    assert comparison_result.correct is True
    assert comparison_result.prediction.option_indices == (1,)
    assert comparison_result.prediction.ambiguous is False


def test_multiple_choice_numeric_label_preserves_duplicate_option_texts() -> None:
    sample = _sample(
        "multiple_choice",
        choices=("9", "12", "18", "18"),
        answer="18",
        metadata={"answer_choice_indices": [2, 3]},
    )

    result = score_vision_response(sample, "3. 18")

    assert result.correct is True
    assert result.prediction.option_indices == (2, 3)
    assert result.prediction.ambiguous is False


def test_yes_no_and_numeric_extraction() -> None:
    yes_no = _sample("yes_no", answer="No")
    numeric = _sample("numeric", answer="1.20")

    assert score_vision_response(yes_no, "No, the object is absent").correct
    assert score_vision_response(numeric, "The final answer is 1.2").correct
    assert numeric_equal(Decimal("1.20"), Decimal("1.21"), absolute_tolerance="0.01")
    assert score_vision_response(_sample("numeric", answer="0.5"), "The answer is .5").correct


def test_yes_no_prefers_explicit_leading_and_terminal_answers() -> None:
    positive = _sample("yes_no", answer="Yes")
    negative = _sample("yes_no", answer="No")

    explicit = score_vision_response(
        positive,
        "Based on the image, the answer is **Yes** because there is no dog.",
    )
    labelled = score_vision_response(positive, "1. Yes. No other object is visible.")
    terminal = score_vision_response(
        negative,
        "Let me think carefully.\n\nThe image contains no clear sign.\n\nNo",
    )
    statement = score_vision_response(negative, "The requested object is absent, so no.")

    assert explicit.correct is True
    assert explicit.prediction.extraction_method == "explicit_answer_marker"
    assert labelled.correct is True
    assert labelled.prediction.extraction_method == "leading_yes_no"
    assert terminal.correct is True
    assert terminal.prediction.extraction_method == "terminal_yes_no_line"
    assert statement.correct is True
    assert statement.prediction.extraction_method == "final_yes_no_statement"


def test_yes_no_combined_alternatives_remain_ambiguous() -> None:
    sample = _sample("yes_no", answer="Yes")

    for response in ("Yes and no", "No and yes"):
        result = score_vision_response(sample, response)
        assert result.correct is False
        assert result.prediction.ambiguous is True
        assert result.reason == "invalid_answer"


def test_numeric_extraction_uses_final_answer_instead_of_trailing_numbers() -> None:
    elapsed_value = _sample("numeric", answer="1")
    peak_year = _sample("numeric", answer="2014")

    value_response = (
        "Based on the chart, the value for Slovenia is **1.0 GPI**.\n\n"
        "The label appears at the end of the bar for 2006."
    )
    year_response = (
        "Based on the chart, the line reaches its peak in the year **2014**.\n\n"
        "The peak value is approximately 2,600."
    )

    assert score_vision_response(elapsed_value, value_response).correct
    assert score_vision_response(peak_year, year_response).correct


def test_numeric_extraction_supports_explicit_answers_and_boxed_values() -> None:
    boxed = _sample("numeric", answer="257897.14")
    final_answer = _sample("numeric", answer="8")

    assert score_vision_response(boxed, r"Final result: $\boxed{257897.14}$").correct
    assert score_vision_response(final_answer, "Reasoning...\n\nFinal Answer: 8").correct


def test_numeric_extraction_parses_comma_decimals_and_standalone_final_lines() -> None:
    difference = _sample("numeric", answer="1541.08")
    standalone = _sample("numeric", answer="3")

    assert score_vision_response(difference, "The difference is **1,541.08 m³**.").correct
    assert score_vision_response(standalone, "Let me count again.\n\n3").correct
    assert score_vision_response(
        _sample("numeric", answer="2600"), "The peak is approximately 2,600."
    ).correct


@pytest.mark.parametrize(
    ("answer", "response"),
    [
        ("35294.6", "The total is 35 294.6 units."),
        ("35294.6", "Value = 35\u00a0294.6"),
        ("-12.5", "Value = −12.5"),
        ("0.001", "Answer: 10^{-3}"),
        ("0.0015", r"The result is 1.5 \times 10^{-3}."),
        ("0.5", r"Answer: \frac{1}{2}"),
        ("0.5", r"Final answer: $\boxed{\frac{1}{2}}$"),
    ],
)
def test_numeric_extraction_handles_grouping_unicode_minus_and_simple_latex(
    answer: str, response: str
) -> None:
    assert score_vision_response(_sample("numeric", answer=answer), response).correct


def test_numeric_extraction_rejects_prompt_hint_echo_and_stale_last_token() -> None:
    hint_sample = _sample("numeric", answer="1.2")
    hint_result = score_vision_response(
        hint_sample,
        'I think the answer is 0.0.\n\nBut let\'s see the hint: "e.g., 1.2,',
    )
    echo_only = extract_vision_answer(
        hint_sample, 'But let\'s see the hint: "e.g., 1.2,'
    )

    stale_sample = _sample("numeric", answer="0")
    stale_result = score_vision_response(
        stale_sample,
        'The sign mentions the number "0" in the middle.\n\nPerhaps "',
    )

    assert hint_result.correct is False
    assert echo_only.valid is False
    assert stale_result.correct is False
    assert stale_result.prediction.valid is False


def test_numeric_percent_semantics_and_percentage_point_mode() -> None:
    percentage_points = _sample("numeric", answer="62")
    ratio = _sample("numeric", answer="0.5")

    semantic_mismatch = score_vision_response(
        percentage_points, "The percentage is **62%**."
    )
    points_match = score_vision_response(
        percentage_points,
        "The percentage is **62%**.",
        percent_mode="percentage_points",
    )

    assert semantic_mismatch.correct is False
    assert points_match.correct is True
    assert points_match.prediction.numeric_value == Decimal("62")
    assert points_match.prediction.numeric_percent is True
    assert score_vision_response(ratio, "Answer: 50%").correct is True
    assert score_vision_response(ratio, "Answer: 0.5%").correct is False
    assert numeric_equal(
        Decimal("62"),
        Decimal("62"),
        prediction_percent=True,
        reference_percent=False,
        percent_mode="percentage_points",
    )
    assert not numeric_equal(
        Decimal("62"),
        Decimal("62"),
        prediction_percent=True,
        reference_percent=False,
        percent_mode="semantic",
    )


def test_free_form_uses_all_reference_answers() -> None:
    sample = _sample(
        "free_form",
        answer="University of California",
        metadata={"reference_answers": ["University of California", "UC"]},
    )

    result = score_vision_response(sample, "UC")

    assert result.correct is True


def test_free_form_uses_final_answer_segments_and_normalizes_dashes() -> None:
    boxed = _sample("free_form", answer="Italy")
    marked = _sample("free_form", answer="Italy")
    bold = _sample("free_form", answer="Inspired")
    ages = _sample("free_form", answer="50-64 years")
    wrong_final = _sample("free_form", answer="4")

    assert score_vision_response(boxed, r"Reasoning...\n\n\boxed{Italy}").correct
    assert score_vision_response(marked, "Based on the chart, it is clear.\n\n**Answer: Italy**").correct
    assert score_vision_response(bold, "Therefore, the fourth emotion is **Inspired**.").correct
    assert score_vision_response(ages, "The group is **50–64 years**.").correct
    assert score_vision_response(wrong_final, "We considered 4 options.\nThe answer is 5.").correct is False


@pytest.mark.parametrize(
    ("answer", "response"),
    [
        ("-12", "12"),
        ("+12", "12"),
        ("12%", "12"),
        ("$12", "12"),
        (".5", "5"),
        ("5!", "5"),
        ("(n+1)!", "n+1"),
        (r"\sqrt{2}", "sqrt{2}"),
        ("(-a+b+3)/6", "(a+b+3)/6"),
        ("(a+b)/6", "a+b/6"),
    ],
)
def test_free_form_preserves_semantic_punctuation(answer: str, response: str) -> None:
    sample = _sample("free_form", answer=answer)

    assert score_vision_response(sample, response).correct is False


def test_free_form_keeps_sentence_stripping_and_decimal_leading_dot() -> None:
    assert score_vision_response(_sample("free_form", answer="Yes"), "Yes!").correct
    assert score_vision_response(_sample("free_form", answer="12"), "12.").correct
    assert score_vision_response(_sample("free_form", answer=".5"), ".5").correct
    assert score_vision_response(_sample("free_form", answer="5!"), "5!").correct
    assert score_vision_response(_sample("free_form", answer="-12"), "-12").correct


def test_multiple_choice_keeps_signs_parentheses_and_factorials_distinct() -> None:
    signed = _sample(
        "multiple_choice",
        choices=("-0.01m", "+0.02m", "0", "+0.01m"),
        answer="A",
    )
    positive = _sample(
        "multiple_choice",
        choices=("-0.01m", "+0.02m", "0", "+0.01m"),
        answer="D",
    )
    starred = _sample(
        "multiple_choice",
        choices=("s", "s+", "s*", "ss"),
        answer="C",
    )
    grouped = _sample(
        "multiple_choice",
        choices=("(a+b+3)/6", "(-a+b+3)/6", "(a+b)/6+3"),
        answer="A",
    )

    assert score_vision_response(signed, "-0.01m").correct
    assert score_vision_response(positive, "+0.01m").correct
    assert score_vision_response(signed, "+0.01m").correct is False
    assert score_vision_response(positive, "-0.01m").correct is False
    assert score_vision_response(starred, "s*").correct
    assert score_vision_response(starred, "s").correct is False
    assert score_vision_response(grouped, "(a+b+3)/6").correct
    assert score_vision_response(grouped, "(-a+b+3)/6").correct is False


def test_truncated_finish_reason_is_scored_invalid() -> None:
    free_form = _sample("free_form", answer="Italy")
    numeric = _sample("numeric", answer="12")

    result = score_vision_response(free_form, "Italy", finish_reason="length")
    numeric_result = score_vision_response(numeric, "12", finish_reason="max_tokens")

    assert result.correct is False
    assert result.reason == "truncated_response"
    assert numeric_result.correct is False
    assert numeric_result.reason == "truncated_response"


def test_wrong_answers_use_mismatch_reasons() -> None:
    choice = _sample("multiple_choice", choices=("red", "blue"), answer="A")
    yes_no = _sample("yes_no", answer="Yes")
    numeric = _sample("numeric", answer="12")
    free_form = _sample("free_form", answer="Italy")

    assert score_vision_response(choice, "blue").reason == "choice_mismatch"
    assert score_vision_response(yes_no, "No").reason == "yes_no_mismatch"
    assert score_vision_response(numeric, "13").reason == "numeric_mismatch"
    assert score_vision_response(free_form, "France").reason == "reference_text_mismatch"
