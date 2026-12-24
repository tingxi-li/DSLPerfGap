#!/usr/bin/env bash
# Reuse the exact original release environments and keep both archives separate.
set -euo pipefail
sed -e 's|/versions|/edges|g' -e 's|pilot\.releases|pilot.edge_lower|g' \
    experiments/pilot/build_releases.sh | bash
