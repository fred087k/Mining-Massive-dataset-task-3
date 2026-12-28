#!/usr/bin/env bash
set -euo pipefail

# Fixed parameters
SPEED=4.69
H3_RES=4
TIME_INT=16
LEN_INT=16
RUNS=3
PARTITIONS=8

# percentage of dataset to include in timing experiments
PERCENTAGES=(0.10 0.25 0.5 0.75 1.00)

mkdir -p ../DataPlotting/timing_logs

for PCT in "${PERCENTAGES[@]}"; do
    echo "=========================================================="
    echo "Running benchmark for ${PCT} of dataset..."
    echo "=========================================================="

    # NOTE: Padding runs can break when the dataset is 0.25 or more
    PADDING_FLAG="--skipPadding"

    LOG_FILE="../DataPlotting/timing_logs/timing_${PCT}.txt"

    python3 -u timing.py \
        --percentageRows "$PCT" \
        --speed "$SPEED" \
        --h3Resolution "$H3_RES" \
        --time_resampling_resolution "$TIME_INT" \
        --length_resampling_resolution "$LEN_INT" \
        --runs "$RUNS" \
        --numPartitions "$PARTITIONS" \
        $PADDING_FLAG | tee "$LOG_FILE"
done

echo "All benchmark runs completed. Logs saved."