#!/bin/bash
#SBATCH --partition=acmegroup
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1              
#SBATCH --cpus-per-task=16
#SBATCH --mem=256GB
#SBATCH --time=1-10:00:00
#SBATCH --output ./Outputs/%j.out
#SBATCH --error ./Outputs/%j.err
#SBATCH --mail-user=rbajpai@andrew.cmu.edu
#SBATCH --mail-type=ALL

module purge
module load aocc/4.0.0 cuda/12.8
module load anaconda3
source activate torch2
# ~/.bashrc sets CC=mpicc, which module purge removes from PATH; torch.compile (Triton)
# needs a working C compiler, so let it pick gcc/clang from PATH instead
unset CC CXX

cd ~/test/conditional_diffusion/   # wherever main.py is

if [ -n "$1" ]; then
    CONFIG_FILE="$1"
    echo "Using provided config: $CONFIG_FILE"
else
    CONFIG_FILE="$HOME/test/conditional_diffusion/configs/Diffusion_Dec2026/unconditional/config_uncond1.yaml"
    echo "Using default config: $CONFIG_FILE"
fi
CONFIG_FILE="${CONFIG_FILE/#\~/$HOME}"

nvidia-smi    # writes the assigned GPU to the .out file
python3 -u main.py --config "$CONFIG_FILE" "${@:2}"   # extra args, e.g. --no-wandb