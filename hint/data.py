"""Convert question, answer and Meta-Hint records to verl's text RL format."""

import argparse
import json
from pathlib import Path

SYSTEM = (
    "You are a helpful AI assistant. A conversation takes place between the "
    "User and the Assistant. The User asks a question, and the Assistant "
    "solves it. Please help me solve this question. Wrap only the final "
    "answer in \\boxed{}."
)


def guided_prompt(messages, hint):
    """Give the rollout a strategy, without modifying the policy prompt."""
    user = messages[-1]
    if user["role"] != "user" or not hint.strip():
        raise ValueError("A rescue needs a user question and a nonempty Meta-Hint")
    content = (
        "Here is a hint to help you solve the problem: "
        + hint.strip()
        + "\n\nQuestion: "
        + user["content"]
    )
    return [*messages[:-1], {**user, "content": content}]


def questions(path):
    with Path(path).open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            item = json.loads(line)
            question = item.get("question") or item.get("problem") or item.get("Q")
            answer = item.get("answer", item.get("A"))
            if not (
                question
                and question.strip()
                and answer is not None
                and str(answer).strip()
            ):
                raise ValueError(f"{path}:{line_no}: expected question and answer")
            hint = item.get("abstract_hint") or item.get("H") or ""
            yield line_no, question.strip(), str(answer).strip(), hint.strip()


def records(path, validation=False):
    for line_no, question, answer, hint in questions(path):
        if not hint and not validation:
            raise ValueError(f"{path}:{line_no}: expected abstract_hint")
        yield {
            "data_source": "hint/math",
            "prompt": [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": question},
            ],
            "ability": "math",
            "reward_model": {"style": "rule", "ground_truth": answer},
            "extra_info": {
                "index": line_no - 1,
                "abstract_hint": "" if validation else hint,
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, help="Write a Parquet file for verl")
    parser.add_argument("--preview", action="store_true")
    parser.add_argument(
        "--validation", action="store_true", help="Build hint-free validation data"
    )
    args = parser.parse_args()
    rows = list(records(args.input, args.validation))
    if not rows:
        parser.error("Empty input")
    if args.preview:
        row = rows[0]
        print("Policy:", row["prompt"][-1]["content"])
        if not args.validation:
            retry = guided_prompt(row["prompt"], row["extra_info"]["abstract_hint"])
            print("Rescue:", retry[-1]["content"])
    if args.output:
        import pyarrow as pa
        import pyarrow.parquet as pq

        args.output.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), args.output)
    print(f"Validated {len(rows)} examples")


if __name__ == "__main__":
    main()
