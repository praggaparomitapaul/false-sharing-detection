#!/bin/bash
#SBATCH -J fs_phoenix
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -o results/slurm-%x-%j.out
# Works with or without Slurm:  bash jobs/THIS.sh   (or: sbatch jobs/THIS.sh)
# STEP 7: run every Phoenix program under perf.
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"; source config/env.sh
[ -d phoenix/inputs ] || python3 phoenix/gen_inputs.py
python3 phoenix/run_phoenix.py
python3 ml/predict.py --data results/phoenix_runs.csv --group name
