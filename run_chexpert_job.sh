#!/bin/bash
# ----------------------------------------------------------------------
# SLURM Job Script for Swin Transformer on CheXpert (SOL Supercomputer)
# ----------------------------------------------------------------------

# Job Name
#SBATCH --job-name=SwinChexpert_5C
#SBATCH --nodes=1                # Number of nodes
#SBATCH --ntasks=1               # Number of tasks (usually 1)
#SBATCH --cpus-per-task=4        # Number of CPUs
#SBATCH --mem=128G                # Memory per node
#SBATCH --gres=gpu:a100:1        # Request 1 A100 GPU
#SBATCH --time=12:00:00          # Max walltime (2 hours)

# Output and Error Logging
mkdir -p slurm_logs
#SBATCH --output=slurm_logs/%j.out
#SBATCH --error=slurm_logs/%j.err

# --- Environment Setup ---

# Load modules and activate environment
module purge
module load mamba
source activate pyEnv

# --- Execution Parameters ---

# 1. Paths (MUST BE UPDATED to your scratch directory paths)
# This should point to the root directory containing the CheXpert-v1.0-small folder
DATA_ROOT="" 
# Output folder for logs and checkpoints
OUTPUT_ROOT=""

# 2. Configuration File
CONFIG_FILE="configs/swin_tiny_chexpert_5class.yaml"

# 3. Distributed Setup (Assuming 1 Node, 1 GPU, so WORLD_SIZE=1)
# These environment variables are standard for PyTorch Distributed
export MASTER_ADDR=$(hostname)
export MASTER_PORT=29500
export WORLD_SIZE=1
export RANK=0

echo "Starting distributed training..."

# Execute the main training script
# The --local_rank argument is automatically set by SLURM/PyTorch Distributed
python main.py \
    --cfg $CONFIG_FILE \
    --data-path $DATA_ROOT \
    --output $OUTPUT_ROOT \
    --tag "chexpert_5class_swin_T" \
    --opts DATA.DATA_PATH $DATA_ROOT \
    --local_rank $RANK
    
echo "Job finished."