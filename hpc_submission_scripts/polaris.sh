#!/bin/bash -l
#PBS -A SYNAPS-I
#PBS -q demand
#PBS -l select=50
#PBS -l place=scatter
#PBS -l walltime=01:00:00  
#PBS -l filesystems=home:eagle
#PBS -N ptycho_vit_polaris

# =============================================================================
# Polaris Multi-Node Multi-GPU Training Script
# Polaris nodes have 4 NVIDIA A100 GPUs
# For PyTorch DDP: 1 rank per GPU = 4 ranks per node
# =============================================================================

# --- Modules ---
if [[ -n "${MODULEFILES_DIR:-}" ]]; then
    module use "$MODULEFILES_DIR"
fi
module load conda
conda activate

# --- Project location ---
# Submit from the repository root or set PROJECT_DIR and CONFIG_PATH via qsub -v.
PROJECT_DIR="${PROJECT_DIR:-${PBS_O_WORKDIR:-$PWD}}"
CONFIG_PATH="${CONFIG_PATH:-configs/polaris/config.yaml}"
cd "$PROJECT_DIR" || exit 1

# --- Fix for multiprocessing socket path issue ---
export TMPDIR=/tmp

# --- Runtime environment ---
export PYTHONFAULTHANDLER=1
export OMP_NUM_THREADS=8
export OMP_PROC_BIND=spread
unset OMP_PLACES
if [[ -n "${WANDB_API_KEY_FILE:-}" ]]; then
    WANDB_API_KEY="$(cat -- "$WANDB_API_KEY_FILE")" || exit 1
    export WANDB_API_KEY
fi

# --- NCCL settings for PyTorch distributed on NVIDIA GPUs ---
export MPICH_GPU_SUPPORT_ENABLED=1
export NCCL_DEBUG=WARN

# --- Fabric settings ---
export FI_CXI_DISABLE_CQ_HUGETLB=1

# --- Calculate distributed training parameters ---
NNODES=$(wc -l < "$PBS_NODEFILE")
NRANKS_PER_NODE=4  # 4 GPUs per Polaris node
NTOTRANKS=$((NNODES * NRANKS_PER_NODE))
TOTAL_GPUS=$NTOTRANKS

echo "=============================================="
echo "Polaris Multi-GPU Training"
echo "=============================================="
echo "Nodes: $NNODES"
echo "Ranks per node: $NRANKS_PER_NODE"
echo "Total ranks: $NTOTRANKS"
echo "Total GPUs: $TOTAL_GPUS"
echo "=============================================="

# --- Launch distributed training ---
# MPI handles rank coordination; Python code uses MPI broadcast for MASTER_ADDR
mpiexec -np ${NTOTRANKS} -ppn ${NRANKS_PER_NODE} --cpu-bind depth \
    python -m ptycho_fm.train --config "$CONFIG_PATH"
