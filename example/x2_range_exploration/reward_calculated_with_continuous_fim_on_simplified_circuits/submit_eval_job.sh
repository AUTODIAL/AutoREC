#!/bin/bash

# Submit from this directory with: sbatch submit_eval_job.sh

#SBATCH --time=12:00:00
#SBATCH --cpus-per-task=2
#SBATCH --nodes=1
#SBATCH --mem-per-cpu=12G
#SBATCH --job-name=x2_continuous_fim_reward_eval
#SBATCH --constraint=turin
#SBATCH --account=rrg-j3goals
#SBATCH --output=%x_slurm-%j.out

set -euo pipefail

RUN_DIR=${SLURM_SUBMIT_DIR:?Submit this job from the continuous-FIM directory}

echo "------------------------------------------------------------"
echo "Running job ${SLURM_JOB_NAME}"
echo "Allocated node: $(hostname)"
echo "Job started at: $(date)"
echo "------------------------------------------------------------"

echo "SLURM job parameters:"
scontrol show job "${SLURM_JOB_ID}"
echo "------------------------------------------------------------"

MODULE_SAVELIST_NAME='basic'
PYTHON_ENV_PATH=$HOME/eis_env

export CUDA_VISIBLE_DEVICES=-1
export PYTHONHASHSEED=0
export TF_NUM_INTRAOP_THREADS=1
export TF_NUM_INTEROP_THREADS=1
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg

module restore "${MODULE_SAVELIST_NAME}"
source "${PYTHON_ENV_PATH}/bin/activate"

cd "$RUN_DIR"

# Optional arguments after the Slurm script are forwarded to evaluate_best.py.
ARGS=("$@")

echo "Running script: evaluate_best.py"
echo "Arguments: ${ARGS[*]}"
time python evaluate_best.py "${ARGS[@]}"

echo "------------------------------------------------------------"
echo "All done!"
echo "Job ended at: $(date)"
echo "------------------------------------------------------------"
