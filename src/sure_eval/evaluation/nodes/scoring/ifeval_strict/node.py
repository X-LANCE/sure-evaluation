def score(ref, text):
    from instruction_following_eval import evaluation_lib as official
    from langdetect import DetectorFactory

    DetectorFactory.seed = 0
    example = official.InputExample(**{k: ref[k] for k in ("key", "prompt", "instruction_id_list", "kwargs")})
    responses = {example.prompt: text}
    strict = official.test_instruction_following_strict(example, responses)
    loose = official.test_instruction_following_loose(example, responses)
    return {"score": float(strict.follow_all_instructions), "loose": float(loose.follow_all_instructions),
            "instruction_ids": example.instruction_id_list, "strict_checks": strict.follow_instruction_list,
            "loose_checks": loose.follow_instruction_list}
