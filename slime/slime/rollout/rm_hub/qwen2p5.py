import re

from .math_utils import extract_answer, grade_answer_mathd, grade_answer_sympy


def _extract_qwen2p5_answer(text: str):
    if "</think>" in text:
        text = text.split("</think>")[-1]
    if "\\boxed" in text:
        ans = extract_answer(text)
        if ans is not None:
            return ans
    patterns = [
        r"(?i)final answer[:：]\s*(.+)",
        r"(?i)answer[:：]\s*(.+)",
        r"最终答案[:：]\s*(.+)",
        r"答案[:：]\s*(.+)",
    ]
    for pat in patterns:
        m = re.search(pat, text)
        if m:
            cand = m.group(1).strip().splitlines()[0].strip()
            return cand
    nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", text)
    if nums:
        return nums[-1]
    return None


def get_qwen2p5_rule_based_reward(response, label):
    model_solution = response
    model_answer = _extract_qwen2p5_answer(model_solution)
    if model_answer is None:
        return 0
    if label == "":
        return 0
    assert isinstance(label, (str, float, int))
    ground_truths = [label]
    processed_ground_truths = []
    for truth in ground_truths:
        truth = str(truth)
        if "\\boxed" in truth:
            processed_truth = extract_answer(truth)
            if processed_truth is not None:
                processed_ground_truths.append(processed_truth)
        else:
            processed_ground_truths.append(truth)
    if not processed_ground_truths:
        return 0
    for ground_truth in processed_ground_truths:
        if grade_answer_mathd(model_answer, ground_truth) or grade_answer_sympy(model_answer, ground_truth):
            return 1
    return 0
