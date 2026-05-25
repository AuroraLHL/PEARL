import argparse
import json
import os
from typing import Any


def _normalize_answer_to_label(answer: Any) -> str:
    if answer is None:
        return ""
    if isinstance(answer, (int, float)):
        return str(float(answer))
    return str(answer)


def _pick_first_key(rec: dict[str, Any], keys: list[str]) -> str | None:
    for k in keys:
        if k in rec:
            return k
    return None


def _parse_csv_keys(s: str | None) -> list[str]:
    if not s:
        return []
    return [x.strip() for x in s.split(",") if x.strip()]


def _default_output_path(input_path: str) -> str:
    if input_path.endswith(".jsonl"):
        return input_path[: -len(".jsonl")] + ".slime.jsonl"
    return input_path + ".slime.jsonl"


def _convert_record(
    rec: dict[str, Any],
    *,
    question_key: str | None,
    answer_key: str | None,
    metadata_keys: list[str],
    keep_other_fields_as_metadata: bool,
) -> dict[str, Any]:
    if question_key is None:
        question_key = _pick_first_key(rec, ["question", "en_question", "prompt", "text"]) or "question"
    if answer_key is None:
        answer_key = _pick_first_key(rec, ["answer", "en_answer", "label"]) or "answer"

    question = rec.get(question_key, "")
    answer = rec.get(answer_key, None)
    out: dict[str, Any] = {"prompt": question, "label": _normalize_answer_to_label(answer)}
    metadata: dict[str, Any] = {}

    for k in metadata_keys:
        if k in rec:
            metadata[k] = rec[k]

    if keep_other_fields_as_metadata:
        for k, v in rec.items():
            if k in {question_key, answer_key}:
                continue
            if k in metadata:
                continue
            metadata[k] = v

    if metadata:
        out["metadata"] = metadata
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=str,
        default="data/rl_data/pearl_cleaned_3.6k.jsonl",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
    )
    parser.add_argument("--question-key", type=str, default=None)
    parser.add_argument("--answer-key", type=str, default=None)
    parser.add_argument("--metadata-keys", type=str, default="data_source,id,Category,Type")
    parser.add_argument("--keep-other-fields-as-metadata", action="store_true", default=True)
    parser.add_argument("--no-keep-other-fields-as-metadata", action="store_false", dest="keep_other_fields_as_metadata")
    args = parser.parse_args()

    output_path = args.output or _default_output_path(args.input)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    metadata_keys = _parse_csv_keys(args.metadata_keys)
    num_in = 0
    num_out = 0
    with open(args.input, "r", encoding="utf-8") as fin, open(output_path, "w", encoding="utf-8") as fout:
        for line in fin:
            line = line.strip()
            if not line:
                continue
            num_in += 1
            rec = json.loads(line)
            if not isinstance(rec, dict):
                continue
            out = _convert_record(
                rec,
                question_key=args.question_key,
                answer_key=args.answer_key,
                metadata_keys=metadata_keys,
                keep_other_fields_as_metadata=bool(args.keep_other_fields_as_metadata),
            )
            fout.write(json.dumps(out, ensure_ascii=False) + "\n")
            num_out += 1

    print(json.dumps({"input": args.input, "output": output_path, "num_in": num_in, "num_out": num_out}))


if __name__ == "__main__":
    main()
