from argparse import Namespace
import unittest

from slime.rollout.filter_hub.dynamic_sampling_filters import check_not_truncated_and_valid_optrl_format
from slime.rollout.filter_hub.dynamic_sampling_filters import validate_optrl_sample_not_truncated_and_valid_format
from slime.utils.types import Sample


class TestDynamicSamplingFilters(unittest.TestCase):
    def test_filter_drops_truncated_samples(self):
        args = Namespace()
        s = Sample(response="<answer>'''python\nprint(1)\n'''</answer>", status=Sample.Status.TRUNCATED)
        out = check_not_truncated_and_valid_optrl_format(args, [s])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "truncated")

    def test_filter_drops_missing_answer_block(self):
        args = Namespace()
        s = Sample(response="plain text", status=Sample.Status.COMPLETED)
        out = check_not_truncated_and_valid_optrl_format(args, [s])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "invalid_format")

    def test_filter_drops_unclosed_code_tag(self):
        args = Namespace()
        resp = "<answer>'''python\nprint(1)\n'''</answer>\n<code>\nprint(2)\n"
        s = Sample(response=resp, status=Sample.Status.COMPLETED)
        out = check_not_truncated_and_valid_optrl_format(args, [s])
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "invalid_format")

    def test_filter_keeps_valid_optrl_format(self):
        args = Namespace()
        resp = "<answer>\n# Implementation:\n'''python\nprint(1)\n'''\n</answer>\n<code>\nprint(2)\n</code>\n"
        s = Sample(response=resp, status=Sample.Status.COMPLETED)
        out = check_not_truncated_and_valid_optrl_format(args, [s])
        self.assertTrue(out.keep)
        self.assertIsNone(out.reason)

    def test_validator_accepts_valid_sample(self):
        args = Namespace()
        resp = "<answer>\n# Implementation:\n'''python\nprint(1)\n'''\n</answer>\n"
        s = Sample(response=resp, status=Sample.Status.COMPLETED)
        out = validate_optrl_sample_not_truncated_and_valid_format(args, s)
        self.assertTrue(out.keep)
        self.assertIsNone(out.reason)

    def test_validator_rejects_truncated_sample(self):
        args = Namespace()
        s = Sample(response="<answer>'''python\nprint(1)\n'''</answer>", status=Sample.Status.TRUNCATED)
        out = validate_optrl_sample_not_truncated_and_valid_format(args, s)
        self.assertFalse(out.keep)
        self.assertEqual(out.reason, "truncated")


if __name__ == "__main__":
    unittest.main()
