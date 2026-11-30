#!/usr/bin/env python3
"""Build the deterministic prompt split from the pinned Countdown revision."""

from __future__ import annotations

import argparse
from pathlib import Path

from datasets import load_dataset

from distill_lab.data import DATASET, REVISION, VERIFIED_CONFIG, build_split, write_split


def prompt_text(row: dict) -> str:
    prompt = row.get("prompt", row.get("messages"))
    if prompt is None:
        raise KeyError("row has neither prompt nor messages")
    if isinstance(prompt, str):
        return prompt
    messages = (
        [message for message in prompt if message.get("role") != "assistant"]
        if isinstance(prompt[0], dict)
        else prompt
    )
    return "\n".join(message["content"] for message in messages)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=2000)
    parser.add_argument("--dev", type=int, default=500)
    parser.add_argument("--test", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("data/splits.json"))
    args = parser.parse_args()

    dataset = load_dataset(DATASET, VERIFIED_CONFIG, revision=REVISION, split="train")
    prompts = [prompt_text(row) for row in dataset]
    total = args.train + args.dev + args.test
    if len(prompts) < total:
        raise SystemExit(f"requested {total} prompts, available {len(prompts)}")

    split = build_split(prompts, args.train, args.dev, args.test, seed=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_split(args.output, split)
    print(f"wrote {args.output} with {len(split['train'])}/{len(split['dev'])}/{len(split['test'])} prompts")


if __name__ == "__main__":
    main()
