#!/bin/bash

# Base directory for configs
CONFIG_DIR="~/test/conditional_diffusion/configs/Diffusion_Dec2026/unconditional"

# Extra arguments for main.py, e.g. "--no-wandb" for TensorBoard only
EXTRA_ARGS=""

# Array of config numbers
CONFIGS=({1..1})

# Submit each job
for config_num in "${CONFIGS[@]}"; do
    sbatch --job-name="train_config_${config_num}" \
           --output="./Outputs/train_config_${config_num}_%j.out" \
           --error="./Outputs/train_config_${config_num}_%j.err" \
           train.sh "$CONFIG_DIR/config_uncond$config_num.yaml" $EXTRA_ARGS
done

echo "Submitted ${#CONFIGS[@]} training jobs"
