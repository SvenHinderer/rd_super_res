#!/bin/bash -l
# SLURM array job that trains and evaluates one run of a list, submitted by scripts/run.sh.
# Adapt the resources to your cluster and add its partition, QOS or account if it needs them
# (#SBATCH lines here, or the environment variables SBATCH_PARTITION, SBATCH_QOS, SBATCH_ACCOUNT).

#SBATCH --job-name=rd_upsampling
#SBATCH --output=logs/%x.%A_%a.out
#SBATCH --error=logs/%x.%A_%a.err

#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=90:00:00
#SBATCH --gres=gpu:1

LIST="$1"
shift
RUN=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "$LIST")

source scripts/env.sh
echo "Node: $(hostname), CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-(not set)}"
nvidia-smi   # shows whether other processes use the GPU

echo "Run: $RUN"
python main.py --run_name "$RUN" "$@"
