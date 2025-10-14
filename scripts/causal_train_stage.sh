#!/usr/bin/env bash

# Lightweight training script for the causal TabICL variant using the temporal prior.
# Paths are resolved relative to the repository root so the script can be run from anywhere.

set -euo pipefail

SCRIPT_DIR="$( cd -- "$( dirname -- "${BASH_SOURCE[0]}" )" &> /dev/null && pwd )"
REPO_DIR="$( cd -- "${SCRIPT_DIR}/.." &> /dev/null && pwd )"

TRAIN_SCRIPT="${REPO_DIR}/src/tabicl/train/causal_run.py"
WANDB_DIR="${REPO_DIR}/wandb"
CHECKPOINT_DIR="${REPO_DIR}/checkpoints/causal_stage"

mkdir -p "${WANDB_DIR}" "${CHECKPOINT_DIR}"

torchrun --standalone --nproc_per_node=1 "${TRAIN_SCRIPT}" \
    --wandb_log True \
    --wandb_project TabICL-Causal \
    --wandb_name CausalStage1 \
    --wandb_dir "${WANDB_DIR}" \
    --wandb_mode online \
    --device cuda \
    --dtype float32 \
    --np_seed 42 \
    --torch_seed 42 \
    --max_steps 2000 \
    --batch_size 32 \
    --micro_batch_size 4 \
    --lr 1e-4 \
    --scheduler cosine_warmup \
    --warmup_proportion 0.02 \
    --gradient_clipping 1.0 \
    --prior_device cpu \
    --batch_size_per_gp 4 \
    --min_features 2 \
    --max_features 20 \
    --max_seq_len 256 \
    --min_train_size 0.1 \
    --max_train_size 0.9 \
    --embed_dim 128 \
    --col_num_blocks 3 \
    --col_nhead 4 \
    --col_num_inds 64 \
    --row_num_blocks 3 \
    --row_nhead 8 \
    --row_num_cls 4 \
    --row_rope_base 100000 \
    --icl_num_blocks 12 \
    --icl_nhead 4 \
    --ff_factor 2 \
    --norm_first True \
    --checkpoint_dir "${CHECKPOINT_DIR}" \
    --save_temp_every 100 \
    --save_perm_every 2000 \
    --edge_prob 0.3 \
    --min_noise_scale 0.01 \
    --max_noise_scale 0.1 \
    --nonlinearity leaky_relu \
    --neg_slope 0.2

