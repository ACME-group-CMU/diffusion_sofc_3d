#!/bin/bash
#SBATCH --partition=batch
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=2-00:00:00
#SBATCH --output ./Outputs/%j.out
#SBATCH --error ./Outputs/%j.err
#SBATCH --mail-user=rbajpai@andrew.cmu.edu
#SBATCH --mail-type=ALL

module purge
module load aocc/4.0.0 cuda/12.8   
module load anaconda3
source activate torch2

cd ~/test/conditional_diffusion

# --- Directory and Paths ---
mkdir -p ./Outputs
mkdir -p ./generated_samples

# --- Inference Arguments ---
CHECKPOINT_PATH="./results/lightning_logs/version_1/checkpoints/best_val_loss-epoch=000-val_loss=0.418012.ckpt" 
OUTPUT_PATH="./generated_samples/run_$(date +%Y%m%d_%H%M%S).npz" 
NUM_SAMPLES=16
IMG_SIZE=32
CHANNELS=1
INF_TIMESTEPS=100
# CONDITION_ARGS="--condition 0.1,0.7,0.2" # Example for conditional
CONDITION_ARGS="" # For unconditional
W_GUIDANCE=3.0
USE_EMA_ARGS="--use_ema"
# USE_EMA_ARGS="" # If not using EMA
NUM_WORKERS=4
SEED=42

# --- Determine GPUs per node for the Python script ---
# This logic attempts to get the GPU count from SLURM environment variables.
# You might need to adjust this based on your specific SLURM setup.
if [ ! -z "$SLURM_GPUS_ON_NODE" ]; then
    GPUS_PYTHON_ARG=$SLURM_GPUS_ON_NODE
elif [[ "$SLURM_JOB_GPUS" == *"gpu:"* ]]; then
    GPUS_PYTHON_ARG=${SLURM_JOB_GPUS##*gpu:}
    GPUS_PYTHON_ARG=${GPUS_PYTHON_ARG%%(*} # Remove (IDX...) part if present
elif [ ! -z "$SLURM_STEP_GPUS" ]; then # SLURM_STEP_GPUS might be a comma-separated list
    GPUS_PYTHON_ARG=$(echo $SLURM_STEP_GPUS | tr ',' '\n' | wc -l)
else
    echo "Warning: Could not reliably determine GPUs per node from SLURM. Defaulting to 1."
    echo "Relevant SLURM vars: SLURM_GPUS_ON_NODE='$SLURM_GPUS_ON_NODE', SLURM_JOB_GPUS='$SLURM_JOB_GPUS', SLURM_STEP_GPUS='$SLURM_STEP_GPUS'"
    GPUS_PYTHON_ARG=1 # Fallback, assuming at least 1 if --gres was used. Adjust if needed.
fi
# Ensure it's a number
if ! [[ "$GPUS_PYTHON_ARG" =~ ^[0-9]+$ ]]; then
    echo "Warning: Parsed GPUS_PYTHON_ARG ('$GPUS_PYTHON_ARG') is not a number. Defaulting to 1."
    GPUS_PYTHON_ARG=1
fi

echo "Python script will be launched with --gpus $GPUS_PYTHON_ARG and --num_nodes $SLURM_NNODES"

# --- Execution ---
srun python3 inference.py \
    --checkpoint_path "${CHECKPOINT_PATH}" \
    --output_path "${OUTPUT_PATH}" \
    --num_samples ${NUM_SAMPLES} \
    --img_size ${IMG_SIZE} \
    --channels ${CHANNELS} \
    --inf_timesteps ${INF_TIMESTEPS} \
    ${CONDITION_ARGS} \
    --w ${W_GUIDANCE} \
    ${USE_EMA_ARGS} \
    --gpus ${GPUS_PYTHON_ARG} \
    --num_nodes ${SLURM_NNODES} \
    --num_workers ${NUM_WORKERS} \
    --seed ${SEED}

echo "Inference finished."
echo "Samples saved to: ${OUTPUT_PATH}"
