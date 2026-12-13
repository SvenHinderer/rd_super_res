#!/bin/bash
# Train and evaluate the runs of experiments.py.
#
#   scripts/run.sh [options] <group | experiment | run | all> [...]
#
# Options:
#   --local         run one after another on this machine instead of submitting SLURM jobs
#   --dummy         quick test of the pipeline: tiny model, few examples, two epochs (configs/dummy.gin);
#                   the runs are stored in <output_dir>_dummy
#   --epochs N      shorter training with N epochs (full model and data), to test the evaluation;
#                   the runs are stored in <output_dir>_epochs<N>
#   --eval-only     evaluate trained runs again (e.g. after changing the metrics)
#   --resolution    only the resolution test with injected point targets of trained runs
#                   (results/resolution.json, models with one input frame), the other results are kept
#   --parallel N    maximum number of SLURM jobs that run at the same time (default: 4)
#
# Examples:
#   scripts/run.sh --local --dummy all     # test the whole pipeline on this machine
#   scripts/run.sh r0_s1                   # the reference model
#   scripts/run.sh core                    # baselines and the runs with several seeds
#   scripts/run.sh all                     # everything
#   scripts/run.sh --epochs 5 all          # all runs with 5 epochs, then: scripts/make_paper.sh --epochs 5
#   scripts/run.sh --resolution core factor4 l1 l1_x4 resnet_flops combined   # resolution test of the trained runs
#
# SLURM: the resources of a job are set in scripts/slurm_job.sh. Partition, QOS and account can be added
# there or given as environment variables of sbatch, e.g. SBATCH_PARTITION=gpu scripts/run.sh all
#
# Runs that are finished and evaluated are skipped, interrupted runs are continued. Do not submit
# runs again while jobs of an earlier submission for them are pending or running. To train a run
# again, delete its directory. `python experiments.py groups` lists the groups, scripts/status.sh
# shows the progress.

set -uo pipefail
cd "$(dirname "$0")/.."

usage() { awk 'NR > 1 { if (!/^#/) exit; sub(/^# ?/, ""); print }' "$0"; }  # the comment above

LOCAL=0
PARALLEL=4
FLAGS=()
SELECTION=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --local) LOCAL=1 ;;
        --dummy) FLAGS+=(--dummy) ;;
        --eval-only) FLAGS+=(--eval_only) ;;
        --resolution) FLAGS+=(--resolution) ;;
        --epochs) FLAGS+=(--epochs "$2"); shift ;;
        --parallel) PARALLEL="$2"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) SELECTION+=("$1") ;;
    esac
    shift
done
if [[ ${#SELECTION[@]} -eq 0 ]]; then
    usage
    exit 1
fi

source scripts/env.sh
RUNS=$(python experiments.py list "${SELECTION[@]}") || exit 1
NUM_RUNS=$(echo "$RUNS" | wc -l)

if [[ $LOCAL -eq 1 ]]; then
    FAILED=()
    for RUN in $RUNS; do
        echo "==================== $RUN ===================="
        if ! python main.py --run_name "$RUN" ${FLAGS[@]+"${FLAGS[@]}"}; then
            FAILED+=("$RUN")
        fi
    done
    echo "==================== Summary ===================="
    echo "$NUM_RUNS runs, ${#FAILED[@]} failed: ${FAILED[*]+"${FAILED[*]}"}"
    [[ ${#FAILED[@]} -eq 0 ]]
else
    if ! command -v sbatch >/dev/null 2>&1; then
        echo "sbatch not found. Use --local to run on this machine." >&2
        exit 1
    fi
    mkdir -p logs
    LIST="logs/runs_$(date +%Y%m%d_%H%M%S).txt"
    echo "$RUNS" > "$LIST"
    if ! sbatch --array="0-$((NUM_RUNS - 1))%${PARALLEL}" scripts/slurm_job.sh "$LIST" ${FLAGS[@]+"${FLAGS[@]}"}; then
        echo "sbatch failed, no runs were submitted." >&2
        exit 1
    fi
    echo "Submitted $NUM_RUNS runs (list: $LIST), at most $PARALLEL at the same time."
fi
