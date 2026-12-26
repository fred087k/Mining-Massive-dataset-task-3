#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

H3_RESOLUTIONS="4 5 6 7"
INTERVALS="2 4 8 16 32 64 128 256 512 1024"

if [[ -z "${MEDIAN:-}" ]]; then
    echo "=== Computing median moving speed ==="
    MEDIAN=$(python -m scripts.median_speed | awk '/median moving speed/ {print $4}')
fi
echo "Median speed: ${MEDIAN} m/s"

for speed in 0.0 1.0 "${MEDIAN}" 20.0; do
    echo
    echo "=== make_results, speed ${speed} m/s ==="
    python -m scripts.make_results "${speed}"
done

echo
echo "=== make_scaling_spearman, speed ${MEDIAN} m/s ==="
python -m scripts.make_scaling_spearman \
    --speed "${MEDIAN}" \
    --methods time length h3 \
    --intervals ${INTERVALS} \
    --resolutions ${H3_RESOLUTIONS}

echo
echo "All done"