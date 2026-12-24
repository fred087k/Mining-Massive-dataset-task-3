#!/usr/bin/env bash
set -euo pipefail

# Fixed parameters
SPEED=4.69
H3_RES=4
TIME_INT=16
LEN_INT=16
RUNS=3
PARTITIONS=8

# percentage of dataset to include in test
PERCENTAGES=(1.00)
# 0.10 0.25 0.5 0.75
mkdir -p logs

for PCT in "${PERCENTAGES[@]}"; do
    echo "=========================================================="
    echo "Running benchmark for ${PCT} of dataset..."
    echo "=========================================================="

    # Padding breaks when the dataset is 0.25 or more
    # PADDING_FLAG="--skipPadding"
    PADDING_FLAG="--skipPadding"


    # if [[ "$PCT" != "0.10" && "$PCT" != "0.25" ]]; then
    #     PADDING_FLAG="--skipPadding"
    # fi

    LOG_FILE="../DataPlotting/timing_logs2/timing_${PCT}.txt"
    # LOG_FILE="logs/timing_${PCT}.txt"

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