#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
# Reuse the pinned private build recipe without changing the pilot sources.
sed -e '/^cd /d' -e 's@/paid\.c@/fixture.c@' -e 's@/probe\.py@/fixture.py@' train/research/incentive/run.sh | bash
