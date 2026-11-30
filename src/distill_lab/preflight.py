"""Environment and pinned-asset checks that do not download model weights."""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from pathlib import Path


def gpu_info() -> dict[str, object]:
    if shutil.which("nvidia-smi") is None:
        return {"available": False, "reason": "nvidia-smi not found"}
    command = [
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free,driver_version",
        "--format=csv,noheader",
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        return {"available": False, "reason": completed.stderr.strip()}
    devices = []
    for line in completed.stdout.strip().splitlines():
        name, total, free, driver = [part.strip() for part in line.split(",")]
        devices.append(
            {
                "name": name,
                "memory_total_mib": int(total.replace(" MiB", "")),
                "memory_free_mib": int(free.replace(" MiB", "")),
                "driver": driver,
            }
        )
    return {"available": True, "devices": devices}


def check_dataset_files(repo_root: Path) -> list[dict[str, object]]:
    from huggingface_hub import HfApi

    manifest = json.loads((repo_root / "data/manifest.json").read_text())
    api = HfApi()
    results = []
    for entry in manifest["files"]:
        info = api.dataset_info(
            manifest["dataset"],
            revision=manifest["revision"],
            files_metadata=True,
        )
        sibling = next(
            (item for item in info.siblings if item.rfilename == entry["path"]), None
        )
        if sibling is None:
            raise RuntimeError(f"missing dataset file: {entry['path']}")
        results.append(
            {
                "path": entry["path"],
                "expected_bytes": entry["bytes"],
                "actual_bytes": sibling.size,
                "matches": sibling.size == entry["bytes"],
            }
        )
    return results


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    report = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": gpu_info(),
        "dataset_files": check_dataset_files(repo_root),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
