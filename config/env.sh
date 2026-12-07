# Sourced by every script and Slurm job.
# After STEP 1, put the module loads that work on Brooks here, e.g.:
#   module load llvm/17
#   module load python/3.11
# (Leave empty if clang, perf and python3 are already on your PATH.)

# Compiler used for the kernels (clang preferred; use gcc if clang has no OpenMP)
export CC=${CC:-clang}

# Slurm partition (only if the machine uses Slurm; Brooks is used directly over ssh)
export FS_PARTITION=${FS_PARTITION:-CHANGE_ME}

# Thread pinning (keeps threads on separate cores, close together)
export OMP_PROC_BIND=close
export OMP_PLACES=cores
