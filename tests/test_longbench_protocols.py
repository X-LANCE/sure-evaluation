"""Compare SURE adapters against frozen, independently sourced LongBench code."""

import ast
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import string

import pytest

from sure_eval.evaluation.nodes.scoring.longbench_classification.node import score as classify
from sure_eval.evaluation.nodes.scoring.longbench_qa.node import score as qa
from sure_eval.evaluation.nodes.scoring.longbench_rouge_l.node import score as summarize


FIXTURES = Path(__file__).parent / "fixtures" / "longbench"
REVISION = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"
PROFILE_METRICS = {
    "multifieldqa_en": "qa_f1_score", "triviaqa": "qa_f1_score",
    "trec": "classification_score", "lsht": "classification_score",
    "multi_news": "rouge_score", "gov_report": "rouge_score", "samsum": "rouge_score",
}


def _official_scorer(*, with_rouge=False):
    """Load only tested definitions; the frozen scripts' CLI/imports never run."""
    fixture = json.loads((FIXTURES / "official_reference.json").read_text(encoding="utf-8"))
    assert fixture["revision"] == REVISION
    metrics = fixture["files"]["LongBench/metrics.py"]
    evaluator = fixture["files"]["LongBench/eval.py"]
    for item in (metrics, evaluator):
        assert hashlib.sha256(item["content"].encode()).hexdigest() == item["sha256"]
    namespace = {"re": re, "string": string, "Counter": Counter}
    if with_rouge:
        namespace["Rouge"] = pytest.importorskip("rouge").Rouge
    selected = {"normalize_answer", "f1_score", "qa_f1_score", "classification_score", "rouge_score"}
    functions = [node for node in ast.parse(metrics["content"]).body
                 if isinstance(node, ast.FunctionDef) and node.name in selected]
    exec(compile(ast.Module(body=functions, type_ignores=[]), "official_metrics", "exec"), namespace)
    evaluator_ast = ast.parse(evaluator["content"])
    mapping = next(node.value for node in evaluator_ast.body
                   if isinstance(node, ast.Assign)
                   and any(isinstance(target, ast.Name) and target.id == "dataset2metric"
                           for target in node.targets))
    metric_names = {ast.literal_eval(key): value.id for key, value in zip(mapping.keys, mapping.values)}
    assert all(metric_names[profile] == name for profile, name in PROFILE_METRICS.items())
    namespace["dataset2metric"] = {profile: namespace[name] for profile, name in PROFILE_METRICS.items()}
    scorer = next(node for node in evaluator_ast.body
                  if isinstance(node, ast.FunctionDef) and node.name == "scorer")
    exec(compile(ast.Module(body=[scorer], type_ignores=[]), "official_eval", "exec"), namespace)
    return namespace["scorer"]


@pytest.mark.parametrize("profile,answers,prediction,expected", [
    ("multifieldqa_en", ["cat"], "cat dog", 2 / 3),
    ("multifieldqa_en", ["the cat"], "CAT!", 1),
    ("multifieldqa_en", ["cat cat dog"], "cat dog dog", 2 / 3),
    ("multifieldqa_en", ["Paris", "Lutetia"], "Lutetia", 1),
    ("multifieldqa_en", ["cat"], "dog", 0),
    ("multifieldqa_en", ["cat"], "", 0),
    ("multifieldqa_en", ["cat"], "cat\ndog", 2 / 3),
    ("triviaqa", ["cat"], "\ncat\ndog", 1),
    ("triviaqa", ["cat"], "dog\ncat", 0),
    ("triviaqa", ["cat"], "\n \ncat", 0),
])
def test_qa_matches_official_profile(profile, answers, prediction, expected):
    result = qa({"answers": answers}, prediction, profile=profile)
    assert result["score"] == pytest.approx(expected)
    assert round(100 * result["score"], 2) == _official_scorer()(
        profile, [prediction], [answers], [])


@pytest.mark.parametrize("profile,answers,classes,prediction,expected", [
    ("trec", ["HUM"], ["HUM", "LOC"], "HUM LOC", 0.5),
    ("trec", ["HUM"], ["HUM", "LOC"], "hum", 0),
    ("trec", ["HUM"], ["HUM", "LOC"], "\nHUM\nLOC", 1),
    ("trec", ["HUM"], ["HUM", "LOC"], "\n \nHUM", 0),
    ("trec", ["HUM"], ["HUM", "LOC"], "", 0),
    # Preserve the pinned evaluator's iteration/removal order on nested names.
    ("trec", ["abc"], ["a", "ab", "abc", "x"], "abc x", 1 / 3),
    ("lsht", ["体育"], ["体育", "财经"], "体育\n财经", 1),
    ("lsht", ["体育", "财经"], ["体育", "财经"], "财经", 1),
])
def test_classification_matches_official_profile(profile, answers, classes, prediction, expected):
    result = classify({"answers": answers, "all_classes": classes}, prediction, profile=profile)
    assert result["score"] == pytest.approx(expected)
    assert round(100 * result["score"], 2) == _official_scorer()(
        profile, [prediction], [answers], classes)


@pytest.mark.parametrize("profile", ["multi_news", "gov_report", "samsum"])
@pytest.mark.parametrize("answers,prediction", [
    (["one two"], "one three"),
    (["cat"], "CAT"),
    (["cat!"], "cat"),
    (["cat cat dog"], "cat dog dog"),
    (["first. second."], "first. third."),
    (["dog", "cat"], "cat"),
    (["cat"], "\ncat\ndog"),
    (["cat"], "\n \ncat"),
    (["cat"], ""),
])
def test_rouge_matches_official_profile(profile, answers, prediction):
    official = _official_scorer(with_rouge=True)
    result = summarize({"answers": answers}, prediction, profile=profile)
    assert round(100 * result["score"], 2) == official(profile, [prediction], [answers], [])


@pytest.mark.parametrize("scorer,profile", [(qa, "triviaqa"), (classify, "trec"), (summarize, "samsum")])
@pytest.mark.parametrize("answers", [None, [], "cat", [None], [""], [" "]])
def test_invalid_reference_answers_are_rejected(scorer, profile, answers):
    with pytest.raises(ValueError):
        scorer({"answers": answers, "all_classes": ["cat"]}, "cat", profile=profile)


@pytest.mark.parametrize("classes", [None, [], "cat", ["cat", "cat"], ["cat", ""], ["dog"]])
def test_classification_requires_a_valid_complete_class_list(classes):
    with pytest.raises(ValueError):
        classify({"answers": ["cat"], "all_classes": classes}, "cat", profile="trec")


@pytest.mark.parametrize("scorer", [qa, classify, summarize])
def test_unknown_profiles_are_rejected(scorer):
    with pytest.raises(ValueError):
        scorer({"answers": ["cat"], "all_classes": ["cat"]}, "cat", profile="unknown")


def test_wrong_rouge_version_fails_instead_of_scoring_zero(monkeypatch):
    from sure_eval.evaluation.nodes.scoring.longbench_rouge_l import node

    monkeypatch.setattr(node, "version", lambda package: "0.0.0")
    with pytest.raises(RuntimeError, match="requires rouge==1.0.1"):
        node.score({"answers": ["cat"]}, "cat", profile="samsum")
