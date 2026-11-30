#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
echo "The trainer has not been implemented yet." >&2
echo "This guard prevents an empty run from producing a result manifest." >&2
exit 2
