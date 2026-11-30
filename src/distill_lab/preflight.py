"""Environment and pinned-asset checks that do not download model weights."""

from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path
from urllib.request import Request, urlopen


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
                "expected_sha256": manifest["checksums"].get(entry["path"]),
            }
        )
    return results


def verify_dataset_checksum(repo_root: Path, path: str) -> bool:
    manifest = json.loads((repo_root / "data/manifest.json").read_text())
    expected = manifest["checksums"].get(path)
    if not expected:
        raise RuntimeError(f"missing checksum for {path}")
    url = (
        f"https://huggingface.co/datasets/{manifest['dataset']}"
        f"/resolve/{manifest['revision']}/{path}"
    )
    request = Request(url, headers={"User-Agent": "distill-lab/0.1"})
    digest = hashlib.sha256()
    with urlopen(request, timeout=60) as response:
        while chunk := response.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest() == expected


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
