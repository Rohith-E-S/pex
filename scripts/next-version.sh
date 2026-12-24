#!/usr/bin/env bash
# Standard semver patch increment based on the highest vMAJOR.MINOR.PATCH tag.
#
#   0.0.1 -> 0.0.2 -> ... -> 0.0.9 -> 0.0.10 -> ...
#
# Never automatically bumps minor or major; tag a minor/major release manually
# when stability or breaking changes warrant it.
#
# Usage:
#   scripts/next-version.sh              # next patch after the highest vX.Y.Z tag
#   scripts/next-version.sh 0.0.9        # 0.0.10
set -euo pipefail

current="${1:-}"
if [ -z "$current" ]; then
    repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    # Only strict vMAJOR.MINOR.PATCH tags count; date/prerelease tags in the
    # same namespace must not hijack or break versioning.
    current="$(git -C "$repo" tag --list 'v*' \
        | grep -E '^v[0-9]+\.[0-9]+\.[0-9]+$' | sed 's/^v//' | sort -V | tail -n1 || true)"
fi
# No tag yet: 0.0.0 + 1 == 0.0.1.
current="${current:-0.0.0}"

if ! [[ "$current" =~ ^([0-9]+)\.([0-9]+)\.([0-9]+)$ ]]; then
    echo "refusing version '$current': expected MAJOR.MINOR.PATCH with numeric components" >&2
    exit 1
fi

major="${BASH_REMATCH[1]}"
minor="${BASH_REMATCH[2]}"
patch="${BASH_REMATCH[3]}"

# 10# forces decimal arithmetic despite any leading zeros.
echo "$((10#$major)).$((10#$minor)).$((10#$patch + 1))"
