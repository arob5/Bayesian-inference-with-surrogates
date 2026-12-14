#!/bin/bash -l
#$ -N frequency_experiment
#$ -j y
#$ -l h_rt=04:00:00
#$ -l mem_per_core=8G
#$ -P robustvb
#$ -pe omp 1
#$ -t 1-72 -tc 18    # 18 setups x 4 chunks = 72 tasks; cap concurrency
#
# Array job for the frequency-estimation experiment. Task IDs and chunk size
# must be compatible: 18 setups ({loglik,clip,fwd} x {N=4,6,8,12,16,24}) and
# 200 reps per setup with a chunk size of 50 yield 72 tasks (task IDs 1-72).
# Each replicate takes roughly 5-15 s, so a task is well under an hour.
#
# Issues with JAX running on CPU clusters:
# https://github.com/jax-ml/jax/issues/1539
# https://github.com/jax-ml/jax/issues/16215

# SGE copies scripts to a spool directory before execution, so dirname "$0"
# does not point to the repo. Use SGE_O_WORKDIR (the submission directory)
# instead. This assumes qsub is run from experiments/frequency/.
REPO_DIR="$(cd "${SGE_O_WORKDIR}/../.." && pwd)"
source "${REPO_DIR}/.venv/bin/activate"
export JAX_ENABLE_X64=1

# Debug and version info
echo "JOB_ID=$JOB_ID SGE_TASK_ID=$SGE_TASK_ID"
hostname
python --version
echo "Git commit: $(git rev-parse HEAD)"

# Scratch space for XLA
export TMPDIR=/scratch/$USER/$JOB_ID.$SGE_TASK_ID
mkdir -p $TMPDIR
trap "rm -rf $TMPDIR" EXIT

# Force CPU-only JAX
export JAX_PLATFORMS=cpu

# Encourage single-threaded computation to avoid XLA compilation conflicts
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUM_INTER_THREADS=1
export NUM_INTRA_THREADS=1
export NPROC=1
export XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1 inter_op_parallelism_threads=1 --xla_force_host_platform_device_count=1"
export TF_CPP_MIN_LOG_LEVEL=2

# Per-job JAX cache to avoid compilation conflicts between concurrent jobs
export JAX_CACHE_DIR=/scratch/$USER/jax_cache_$JOB_ID.$SGE_TASK_ID
mkdir -p $JAX_CACHE_DIR
trap "rm -rf $TMPDIR $JAX_CACHE_DIR" EXIT

# Convert SGE 1-based task ID to 0-based Python indexing
TASK_ID=$((SGE_TASK_ID - 1))

# Sleep 0-30 seconds to stagger JAX compilation across concurrent jobs
sleep $((RANDOM % 30))

exec python -u "${REPO_DIR}/experiments/frequency/runner.py" \
    --task-id ${TASK_ID} \
    --rep-chunk-size 50 \
    --experiment-name frequency
