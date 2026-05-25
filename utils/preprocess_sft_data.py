import json
import re
from pathlib import Path
import pandas as pd


def split_response_with_tool_mask(response: str) -> list[dict]:
    messages = []
    if not response:
        return messages
    pattern = re.compile(r"<interpreter>.*?</interpreter>", re.DOTALL)
    last_end = 0
    for match in pattern.finditer(response):
        pre_text = response[last_end : match.start()]
        if pre_text:
            messages.append({"role": "assistant", "content": pre_text, "step_loss_mask": 1})
        tool_text = response[match.start() : match.end()]
        if tool_text:
            messages.append({"role": "assistant", "content": tool_text, "step_loss_mask": 0})
        last_end = match.end()
    tail_text = response[last_end:]
    if tail_text:
        messages.append({"role": "assistant", "content": tail_text, "step_loss_mask": 1})
    return messages


def convert_jsonl_to_parquet(src_path: str, dst_path: str) -> None:
    records = []
    src = Path(src_path)
    with src.open("r", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            system_prompt = obj.get("system_prompt", "")
            user_prompt = obj.get("user_prompt", "")
            response = obj.get("response", "")
            messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}]
            messages.extend(split_response_with_tool_mask(response))
            records.append({"messages": messages})
    df = pd.DataFrame.from_records(records)
    dst = Path(dst_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(dst, index=False)


if __name__ == "__main__":
    src = "slime/examples/optrl/optrl-data/aug_1.8k_qa_sft_data.jsonl"  # TODO: set your input path
    dst = "slime/examples/optrl/optrl-data/aug_1.8k_qa_sft.parquet"  # TODO: set your output path
    convert_jsonl_to_parquet(src, dst)
