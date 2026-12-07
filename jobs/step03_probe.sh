#!/bin/bash
#SBATCH -J fs_probe
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 01:00:00
#SBATCH -o results/slurm-%x-%j.out
# Works with or without Slurm:  bash jobs/THIS.sh   (or: sbatch jobs/THIS.sh)
# STEP 3: which counter separates false sharing on this CPU?
cd "${SLURM_SUBMIT_DIR:-$(cd "$(dirname "$0")/.." && pwd)}"; source config/env.sh
lscpu | grep "Model name"
make kernels CC=$CC
python3 tools/detect_events.py
python3 tools/probe_events.py --threads 8
