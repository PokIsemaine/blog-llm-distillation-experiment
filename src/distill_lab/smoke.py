"""Smoke checks that can run without a GPU."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

from distill_lab.data import DATASET, REVISION, build_split
from distill_lab.parser import score_completion
from distill_lab.preflight import verify_dataset_checksum


def _dataset_check() -> dict[str, object]:
    from huggingface_hub import HfApi

    info = HfApi().dataset_info(
        DATASET,
        revision=REVISION,
        files_metadata=True,
    )
    paths = {item.rfilename: item.size for item in info.siblings}
    required = [
        "test/test-00000-of-00001.parquet",
        "all/train-00000-of-00001.parquet",
        "verified_Qwen3-4B-Instruct-2507/train-00000-of-00001.parquet",
    ]
    missing = [path for path in required if path not in paths]
    if missing:
        raise RuntimeError(f"missing pinned dataset files: {missing}")
    return {path: paths[path] for path in required}


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    split = build_split([f"smoke-{i}" for i in range(64)], 32, 16, 16, seed=0)
    check = score_completion("<answer>(2 + 3) * 4</answer>", [2, 3, 4], 20)
    if not check.correct:
        raise RuntimeError("parser smoke failed")

    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    manifest = {
        "schema_version": 1,
        "experiment_id": "smoke",
        "status": "skeleton",
        "code_ref": f"git:{commit}",
        "dataset": {"name": DATASET, "revision": REVISION},
        "checks": {
            "parser": "pass",
            "split_sizes": {name: len(values) for name, values in split.items()},
            "dataset_files": _dataset_check(),
            "dataset_checksum": {
                "test/test-00000-of-00001.parquet": verify_dataset_checksum(
                    repo_root, "test/test-00000-of-00001.parquet"
                )
            },
        },
        "note": "No model was loaded. This manifest only records the skeleton smoke.",
    }
    output = repo_root / "results" / "manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
