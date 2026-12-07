#!/bin/bash
#SBATCH -J fs_train
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 08:00:00
#SBATCH -o results/slurm-%x-%j.out
# Works with or without Slurm:  bash jobs/THIS.sh   (or: sbatch jobs/THIS.sh)
# STEP 5: full training dataset (180 kernels x 3 thread counts x 2 sizes x 5 repeats).
# Safe to resubmit: finished runs are skipped.
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"; source config/env.sh
python3 tools/run_experiments.py --mode train
