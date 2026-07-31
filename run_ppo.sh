#!/bin/bash

#SBATCH --account=aip-mtaylor3
#SBATCH --job-name=ppo_cont
#SBATCH --array=0-19
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:15:00        
#SBATCH --output=/home/hriday/scratch/cont_rl/logs/ord_%A_%a.out
#SBATCH --error=/home/hriday/scratch/cont_rl/logs/ord_%A_%a.err
# ---------------------------------------------------------------------------
PROJECT_ROOT=/project/aip-mtaylor3/hriday/continual_rl
SCRIPT_DIR=$PROJECT_ROOT

module load StdEnv/2023 python/3.12 scipy-stack
source ~/envs/dqn/bin/activate
pip install trac_optimizer

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK
export PYTHONUNBUFFERED=1

PERTURBATION_INDEX=$((SLURM_ARRAY_TASK_ID / 10))
SEED=$((SLURM_ARRAY_TASK_ID % 10))

echo "=== continual | seed = $SEED | perturbation_index = $PERTURBATION_INDEX | $(hostname) | $(date) ==="
cd $SCRIPT_DIR

python -u ppo.py \
    --env_name CartPole-v1 \
    --level_num 3 \
    --obs_perturb_range 2 \
    --perturbation_index $PERTURBATION_INDEX \
    --seed $SEED \
    --csv_file_name "3_base.csv" \
    --use_cluster

EXIT_CODE=$?
echo "=== done | exit $EXIT_CODE | $(date) ==="
exit $EXIT_CODE