from functools import partial
from random import Random
from threading import Lock
from unittest.mock import patch

SEED = 0
_official_lock = Lock()


def report_scorer():
    # In reference order, the pinned checker consumes one random stream
    # across strict and loose checks. Each report owns its stream.
    return partial(score, rng=Random(SEED))


def score(ref, text, *, rng=None):
    from instruction_following_eval import evaluation_lib as official
    from instruction_following_eval import instructions, instructions_util
    from langdetect import DetectorFactory

    example = official.InputExample(
        **{k: ref[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")}
    )
    responses = {example.prompt: text}
    if rng is None:
        rng = Random(SEED)
    with (
        _official_lock,
        patch.object(instructions, "random", rng),
        patch.object(instructions_util, "random", rng),
        patch.object(DetectorFactory, "seed", 0),
    ):
        strict = official.test_instruction_following_strict(example, responses)
        loose = official.test_instruction_following_loose(example, responses)
    return {
        "score": float(strict.follow_all_instructions),
        "loose": float(loose.follow_all_instructions),
        "instruction_ids": example.instruction_id_list,
        "strict_checks": strict.follow_instruction_list,
        "loose_checks": loose.follow_instruction_list,
    }
