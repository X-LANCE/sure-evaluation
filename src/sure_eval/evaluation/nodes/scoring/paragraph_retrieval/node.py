import re


def score(ref, text):
    # LongBench passage_retrieval_en credits the fraction of mentioned numbers
    # matching a gold paragraph, taking the best score across gold answers.
    gold = [re.fullmatch(r"Paragraph (\d+)", answer)[1] for answer in ref["answers"]]
    numbers = re.findall(r"\d+", text)
    value = max(numbers.count(target) / len(numbers) for target in gold) if numbers else 0.0
    return {"score": value, "extracted": numbers, "gold": gold}
