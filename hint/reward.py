"""Math-Verify reward shared by training and evaluation."""


def last_boxed(text):
    marker = "\\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return None
    start += len(marker)
    depth = 1
    for end in range(start, len(text)):
        if text[end] == "{":
            depth += 1
        elif text[end] == "}":
            depth -= 1
            if depth == 0:
                return text[start:end].strip()
    return None


def compute_score(data_source, solution_str, ground_truth, extra_info=None, **kwargs):
    answer = last_boxed(solution_str)
    if not answer:
        return 0.0
    gold = str(ground_truth).strip()
    gold = last_boxed(gold) or gold
    if gold == answer:
        return 1.0
    from math_verify import parse, verify

    expected = parse("\\boxed{" + gold + "}", parsing_timeout=None)
    actual = parse("\\boxed{" + answer + "}", parsing_timeout=None)
    return float(
        bool(expected and actual) and verify(expected, actual, timeout_seconds=None)
    )
