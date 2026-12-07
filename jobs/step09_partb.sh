#!/bin/bash
#SBATCH -J fs_partb
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -o results/slurm-%x-%j.out
# Works with or without Slurm:  bash jobs/THIS.sh   (or: sbatch jobs/THIS.sh)
# STEP 9: Part-B kernels (FORCE_MEM=0) at -O0/-O2/-O3, measured and labelled by the detector.
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"; source config/env.sh
make partb CC=$CC
python3 tools/run_experiments.py --mode partb
python3 ml/predict.py --data results/partb_runs.csv --group name,opt
