#!/usr/bin/env bash
# Odometer versioning while the major is a single digit (0-9):
#
#   0.0.1 -> 0.0.2 -> ... -> 0.0.9 -> 0.1.0 -> ... -> 0.9.9 -> 1.0.0
#   ... -> 9.9.9 -> 10.0.0
#
# Once the major exceeds 9 the odometer would stall, so switch to plain
# semver patch increments (minor and major stay fixed, patch grows past 9):
#
#   10.0.0 -> 10.0.1 -> 10.0.2 -> ...
#
# Usage:
#   scripts/next-version.sh              # next version after the highest vX.Y.Z tag
#   scripts/next-version.sh 0.0.9        # 0.1.0
#   scripts/next-version.sh 10.0.0       # 10.0.1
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

# Past the single-digit odometer range: plain semver patch increment.
# (10# forces decimal arithmetic despite any leading zeros.)
if [ "$((10#$major))" -gt 9 ]; then
    echo "$((10#$major)).$((10#$minor)).$((10#$patch + 1))"
    exit 0
fi

patch=$((10#$patch + 1))
if [ "$patch" -gt 9 ]; then patch=0; minor=$((10#$minor + 1)); fi
if [ "$minor" -gt 9 ]; then minor=0; major=$((10#$major + 1)); fi

# 10# normalization also strips any leading zeros from the untouched parts.
echo "$((10#$major)).$((10#$minor)).$((10#$patch))"
