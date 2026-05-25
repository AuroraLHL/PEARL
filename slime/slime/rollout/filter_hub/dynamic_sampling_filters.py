import torch

from slime.rollout.filter_hub.base_types import DynamicFilterOutput
from slime.utils.types import Sample

__all__ = [
    "check_reward_nonzero_std",
    "check_not_truncated_and_valid_optrl_format",
    "validate_optrl_sample_not_truncated_and_valid_format",
]


def check_reward_nonzero_std(args, samples: list[Sample], **kwargs):
    rewards = [sample.get_reward_value(args) for sample in samples]
    keep = torch.tensor(rewards, dtype=torch.float).std() > 0.0
    return DynamicFilterOutput(
        keep=keep,
        reason=None if keep else f"zero_std_{round(rewards[0], 1)}",
    )


def _has_balanced_tag(text: str, tag: str) -> bool:
    t = text.lower()
    open_tag = f"<{tag}>"
    close_tag = f"</{tag}>"
    open_count = t.count(open_tag)
    close_count = t.count(close_tag)
    if open_count == 0 and close_count == 0:
        return True
    if open_count != close_count:
        return False
    if open_count == 0:
        return False
    return t.find(open_tag) < t.rfind(close_tag)


def _is_valid_optrl_format(text: str) -> bool:
    t = text.lower()
    if "<answer>" not in t or "</answer>" not in t:
        return False

    answer_start = t.find("<answer>")
    answer_end = t.rfind("</answer>")
    if answer_start >= answer_end:
        return False
    answer_body = text[answer_start + len("<answer>") : answer_end]
    answer_body_l = answer_body.lower()
    has_python_block = ("'''python" in answer_body_l and "'''" in answer_body_l) or (
        "```python" in answer_body_l and "```" in answer_body_l
    )
    if not has_python_block:
        return False

    if not _has_balanced_tag(text, "code"):
        return False
    if not _has_balanced_tag(text, "interpreter"):
        return False
    return True


def check_not_truncated_and_valid_optrl_format(args, samples: list[Sample], **kwargs):
    for sample in samples:
        if sample.status == Sample.Status.TRUNCATED:
            return DynamicFilterOutput(keep=False, reason="truncated")
        if sample.status == Sample.Status.ABORTED:
            return DynamicFilterOutput(keep=False, reason="aborted")
        # if not _is_valid_optrl_format(sample.response):
        #     return DynamicFilterOutput(keep=False, reason="invalid_format")
    return DynamicFilterOutput(keep=True, reason=None)


def validate_optrl_sample_not_truncated_and_valid_format(args, sample: Sample, **kwargs):
    if sample.status == Sample.Status.TRUNCATED:
        return DynamicFilterOutput(keep=False, reason="truncated")
    if sample.status == Sample.Status.ABORTED:
        return DynamicFilterOutput(keep=False, reason="aborted")
    if not _is_valid_optrl_format(sample.response):
        return DynamicFilterOutput(keep=False, reason="invalid_format")
    return DynamicFilterOutput(keep=True, reason=None)
