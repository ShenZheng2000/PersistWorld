# basic activations
# conda activate /scratch/$USER/envs/persistworld
# export PERSISTWORLD_DATA=/scratch/$USER/PersistWorld/data

# original command: OOM on our GPUs
# torchrun --nproc_per_node=6 tools/train.py --variant main --out runs/main

# Low-memory configs (activation checkpointing only; same math, same mIoU/IoU). Pick ONE by GPU memory:
#   lowmem1 = checkpoint writer+reader+evolver, ~11K MiB at start, slowest  -> 24 GB cards (e.g. RTX 3090)
#   lowmem3 = checkpoint evolver only,          ~17K MiB at start, faster   -> 48 GB cards
# Restarting with the same --out resumes from last.pt.

# 24 GB cards
# torchrun --nproc_per_node=8 tools/train.py --variant main --config configs/lowmem1.json --out /scratch/$USER/PersistWorld/runs/main_lowmem1

# 48 GB cards
# torchrun --nproc_per_node=8 tools/train.py --variant main --config configs/lowmem3.json --out /scratch/$USER/PersistWorld/runs/main_lowmem3

# [DEBUG] 1 GPU, 1 epoch: check peak memory (nvidia-smi) and sec/update
# CUDA_VISIBLE_DEVICES=0 torchrun --nproc_per_node=1 tools/train.py --config configs/lowmem3.json --out /scratch/$USER/PersistWorld/runs/dbg3 --epochs 1
