#!/usr/bin/env bash
# Downloads ATP tour-level match results (one CSV per year) into data/raw/.
# Source: TML-Database, which uses the same column format as Jeff Sackmann's tennis_atp
# and is updated through 2026. Run from the repo root:  bash scripts/download_data.sh
set -euo pipefail
mkdir -p data
if [ -d data/raw/.git ]; then
  git -C data/raw pull --quiet
else
  git clone --quiet --depth 1 https://github.com/Tennismylife/TML-Database data/raw
fi
echo "Done. Yearly files are in data/raw/ (e.g. data/raw/2023.csv)"
