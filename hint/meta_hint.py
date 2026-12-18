"""Distill a one-sentence strategy for each question before RL training."""

import argparse
import json
from pathlib import Path

from hint.data import questions

TEACHER = """* Role and Goal

You are a top-tier problem-solving expert and a master educator.
Your goal is not to solve the problem, but to distill the single most critical "Core Insight" or "Aha! Moment" required to find the solution.

* Core Task

You will be given a [Question] and its final [Answer].
Your sole job is to reverse-engineer the most likely solution path and identify the crucial "mental bridge", the non-obvious insight, change in perspective, or core principle, that unlocks the problem.

* Thinking Framework

Analyze the Gap: First, understand the [Question] and look at the [Answer].
The core difficulty lies in the conceptual space between them.
What makes bridging this gap non-trivial?
Reconstruct the "Hidden" Step: Mentally construct the most elegant solution path.
In that path, what is the single most pivotal, non-obvious leap of logic or application of a principle that a student is most likely to miss?
Distill the Insight: Condense this pivotal leap into an extremely short, potent, and core-focused sentence. This sentence is the key that unlocks the door, not the map of the room.

* Constraints

Absolute Brevity: The insight must be a single sentence, ideally under 20 words.
No Spoilers: The insight must not reveal any part of the [Answer] or the specific numbers used to calculate it.
Inspirational, Not Instructional: It should inspire thought ("heuristic"), not provide a step-by-step recipe ("algorithmic").
Target the Crux: It must address the most critical linchpin that makes the entire solution possible.

* Output Format

Directly output the single, distilled "Core Insight". Do not include any other explanations, headings, or conversational text."""


def teacher_prompt(question, answer):
    return [
        {"role": "system", "content": TEACHER},
        {
            "role": "user",
            "content": f"### Question:\n{question}\n\n### Answer:\n{answer}",
        },
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--tp", type=int, default=1, help="Tensor parallel size")
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()
    rows = list(questions(args.input))
    if not rows or args.batch_size < 1 or args.tp < 1:
        parser.error(
            "Expected nonempty input and positive batch and tensor parallel sizes"
        )
    if args.output.exists():
        parser.error("Choose a new output path")

    from vllm import LLM, SamplingParams

    model = LLM(model=args.model, tensor_parallel_size=args.tp)
    sampling = SamplingParams(temperature=0.0, max_tokens=128)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as target:
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i : i + args.batch_size]
            chats = [teacher_prompt(q, a) for _, q, a, _ in batch]
            outputs = model.chat(chats, sampling_params=sampling, use_tqdm=False)
            for (line, q, a, _), output in zip(batch, outputs, strict=True):
                response = output.outputs[0]
                hint = response.text.strip()
                if not hint or response.finish_reason == "length":
                    raise ValueError(f"Missing or truncated hint at input line {line}")
                record = {"question": q, "answer": a, "abstract_hint": hint}
                target.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
