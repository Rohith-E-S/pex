#!/usr/bin/env bash
# Odometer versioning: every component is exactly one digit (0-9).
#
#   0.0.1 -> 0.0.2 -> ... -> 0.0.9 -> 0.1.0 -> ... -> 0.9.9 -> 1.0.0
#
# Usage:
#   scripts/next-version.sh              # next version after the highest vX.Y.Z tag
#   scripts/next-version.sh 0.0.9        # 0.1.0
set -euo pipefail

current="${1:-}"
if [ -z "$current" ]; then
    repo="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
    current="$(git -C "$repo" tag --list 'v[0-9]*.[0-9]*.[0-9]*' \
        | sed 's/^v//' | sort -V | tail -n1)"
fi
# No tag yet: 0.0.0 + 1 == 0.0.1.
current="${current:-0.0.0}"

if ! [[ "$current" =~ ^([0-9])\.([0-9])\.([0-9])$ ]]; then
    echo "refusing version '$current': every component must be a single digit" >&2
    exit 1
fi

major="${BASH_REMATCH[1]}"
minor="${BASH_REMATCH[2]}"
patch="${BASH_REMATCH[3]}"

patch=$((patch + 1))
if [ "$patch" -gt 9 ]; then patch=0; minor=$((minor + 1)); fi
if [ "$minor" -gt 9 ]; then minor=0; major=$((major + 1)); fi

echo "$major.$minor.$patch"
