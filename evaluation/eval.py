"""Run hint-free evaluation on one or more GPUs with Ray and vLLM."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean

from hint.data import SYSTEM
from hint.reward import compute_score

DATA_ROOT = os.environ.get("HINT_DATA_ROOT", "./data")


TASK_PATHS = {
    "math500": os.path.join(DATA_ROOT, "MATH-500", "test.jsonl"),
    "aime24": os.path.join(DATA_ROOT, "aime24", "aime24.jsonl"),
    "aime25": os.path.join(DATA_ROOT, "aime25", "aime25.jsonl"),
    "amc": os.path.join(DATA_ROOT, "AMC", "amc.jsonl"),
    "minerva": os.path.join(DATA_ROOT, "minerva", "minerva.jsonl"),
    "olympiad": os.path.join(DATA_ROOT, "olympiad", "olympiad.jsonl"),
    "openr1": os.path.join(DATA_ROOT, "openr1", "openr1.jsonl"),
    "gpqa_d": os.path.join(DATA_ROOT, "GPQA-D", "gpqa.jsonl"),
    "arc_c": os.path.join(DATA_ROOT, "ARC_c", "arc_c.jsonl"),
    "mmlu_pro": os.path.join(DATA_ROOT, "mmlu_pro", "mmlu_pro.jsonl"),
    "mmlu_pro_1k": os.path.join(DATA_ROOT, "mmlu_pro", "mmlu_pro-1k.jsonl"),
}

TASK_CONFIG = {
    "default": {"sampling": {"temperature": 0.6, "max_tokens": 32000}, "repeat": 1},
    "overrides": {
        "aime24": {"repeat": 32},
        "mmlu_pro": {"sampling": {"max_tokens": 16000}},
    },
}


def load_dataset(path):
    items = []
    with open(path, encoding="utf-8") as source:
        for i, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            question = row.get("problem") or row.get("question")
            answer = row.get("answer", row.get("target"))
            if not question or answer is None or not str(answer).strip():
                raise ValueError(f"{path}:{i}: missing question or answer")
            items.append((question, str(answer).strip()))
    if not items:
        raise ValueError(f"{path}: empty dataset")
    return items


def task_config(task, overrides):
    sampling = {}
    repeat = 1
    for config in (TASK_CONFIG, overrides):
        for layer in (
            config.get("default", {}),
            config.get("overrides", {}).get(task, {}),
        ):
            sampling.update(layer.get("sampling", {}))
            repeat = int(layer.get("repeat", repeat))
    if repeat < 1 or "n" in sampling:
        raise ValueError("Use a positive repeat count instead of sampling.n")
    return sampling, repeat


class VLLMWorker:
    def __init__(self, args, seed):
        from vllm import LLM

        self.args = args
        self.llm = LLM(
            model=args.model_path,
            dtype=args.dtype,
            seed=seed,
            enforce_eager=not args.no_enforce_eager,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )

    def prompt(self, question):
        if not self.args.use_chat_template:
            return self.args.plain_system_prompt.format(QUESTION=question)
        chat = [
            {"role": "system", "content": self.args.chat_system_prompt},
            {"role": "user", "content": question},
        ]
        return {
            "prompt_token_ids": self.llm.get_tokenizer().apply_chat_template(
                chat, add_generation_prompt=True, tokenize=True, return_dict=False
            )
        }

    def generate(self, questions, sampling):
        from vllm import SamplingParams

        outputs = self.llm.generate(
            [self.prompt(q) for q in questions],
            SamplingParams(**sampling),
            use_tqdm=False,
        )
        return [out.outputs[0].text for out in outputs]


def evaluate(task, items, workers, batch_size, sampling, repeat, output):
    import ray

    # AIME uses the mean of 32 draws per problem, not best-of-32.
    rows = list(enumerate(items)) * repeat
    width = batch_size * len(workers)
    correct = 0
    for start in range(0, len(rows), width):
        batch = rows[start : start + width]
        shards = [batch[i :: len(workers)] for i in range(len(workers))]
        jobs = [
            (shard, worker.generate.remote([q for _, (q, _) in shard], sampling))
            for worker, shard in zip(workers, shards)
            if shard
        ]
        for shard, job in jobs:
            for (idx, (question, gold)), pred in zip(shard, ray.get(job), strict=True):
                hit = bool(compute_score(task, pred, gold))
                row = {
                    "task": task,
                    "index": idx,
                    "question": question,
                    "ground_truth": gold,
                    "prediction": pred,
                    "is_correct": hit,
                }
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
                correct += int(hit)
        output.flush()
    metric = "pass@1" if repeat == 1 else f"avg@{repeat}"
    score = correct / len(rows)
    print(f"{task} {metric}: {correct}/{len(rows)} = {score:.2%}")
    return score


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", required=True)
    parser.add_argument(
        "--tasks", nargs="+", choices=sorted(TASK_PATHS), default=["math500", "aime24"]
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs/predictions.jsonl")
    )
    parser.add_argument(
        "--num_workers", type=int, default=0, help="0 uses all available GPUs"
    )
    parser.add_argument("--use_chat_template", action="store_true")
    parser.add_argument("--chat_system_prompt", default=SYSTEM)
    parser.add_argument(
        "--plain_system_prompt", default=SYSTEM.replace("{}", "{{}}") + "\n{QUESTION}"
    )
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--no_enforce_eager", action="store_true")
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--task_config_path", type=Path)
    parser.add_argument(
        "--check", action="store_true", help="Validate inputs without loading a model"
    )
    args = parser.parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        parser.error("Expected positive batch size and non-negative worker count")
    cfg = (
        json.loads(args.task_config_path.read_text(encoding="utf-8"))
        if args.task_config_path
        else {}
    )
    datasets = {}
    for task in args.tasks:
        items = load_dataset(TASK_PATHS[task])
        sampling, repeat = task_config(task, cfg)
        print(f"{task}: {len(items)} questions x {repeat}, {sampling}")
        datasets[task] = (items, sampling, repeat)
    if args.check:
        return

    import ray

    ray.init()
    try:
        gpus = int(ray.available_resources().get("GPU", 0))
        count = args.num_workers or gpus
        if not 1 <= count <= gpus:
            parser.error(f"{gpus} GPUs available, need one per worker")
        worker_cls = ray.remote(num_gpus=1)(VLLMWorker)
        workers = [worker_cls.remote(args, i) for i in range(count)]
        scores = []
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8") as output:
            for task, (items, sampling, repeat) in datasets.items():
                scores.append(
                    evaluate(
                        task, items, workers, args.batch_size, sampling, repeat, output
                    )
                )
        print(f"Mean across tasks: {mean(scores):.2%}")
    finally:
        ray.shutdown()


if __name__ == "__main__":
    main()
