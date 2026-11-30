"""Pinned dataset access and deterministic split construction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

DATASET = "HuggingFaceTB/Countdown-Task-GOLD"
REVISION = "a858e1a9b61f8687b5ecd513566499dcdfea5c39"
VERIFIED_CONFIG = "verified_Qwen3-4B-Instruct-2507"


def prompt_hash(prompt: str) -> str:
    return hashlib.sha256(prompt.encode("utf-8")).hexdigest()


def build_split(
    prompts: list[str],
    train: int,
    dev: int,
    test: int,
    seed: int = 0,
) -> dict[str, list[str]]:
    if train < 0 or dev < 0 or test < 0:
        raise ValueError("split sizes must be non-negative")
    if train + dev + test > len(prompts):
        raise ValueError(
            f"requested {train + dev + test} prompts from {len(prompts)} available"
        )

    ordered = sorted(prompts, key=lambda text: prompt_hash(f"{seed}:{text}"))
    return {
        "train": ordered[:train],
        "dev": ordered[train : train + dev],
        "test": ordered[train + dev : train + dev + test],
    }


def write_split(path: Path, split: dict[str, list[str]]) -> None:
    payload = {
        "dataset": DATASET,
        "revision": REVISION,
        "config": VERIFIED_CONFIG,
        "prompt_hashes": {
            name: [prompt_hash(prompt) for prompt in prompts]
            for name, prompts in split.items()
        },
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
