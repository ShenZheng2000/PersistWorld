# basic activations
# conda activate /scratch/$USER/envs/persistworld
# export PERSISTWORLD_DATA=/scratch/$USER/PersistWorld/data

# original command: OOM on our GPUs
# torchrun --nproc_per_node=6 tools/train.py --variant main --out runs/main

# Low-memory configs (activation checkpointing only; same math, same mIoU/IoU). Pick ONE by GPU memory:
#   lowmem1 = checkpoint writer+reader+evolver, ~11K MiB at start, slowest  -> 24 GB cards (e.g. RTX 3090)

# Restarting with the same --out resumes from last.pt.


# 24 GB cards
# torchrun --nproc_per_node=8 tools/train.py --variant main --config configs/lowmem1.json --out /scratch/$USER/PersistWorld/runs/main_lowmem1


# 24 GB cards, visibility-weighted (VW) variant, 40 epochs
# =============================================================================
# Changes vs. persistworld_occ3d.json:
#
# 1. Grid Loss: Visible-only -> Full-volume supervision
#
#    Voxel Type           Original    VW      Parameter
#    --------------------------------------------------------------
#    Visible   Occupied      1        1
#    Visible   Free          4        4       free_weight
#    Invisible Occupied      0        1       (on when outside_free_weight is set)
#    Invisible Free          0        0.5     outside_free_weight
#
# 2. Ray Loss: Reduced free-space weight
#    ray_free_weight        4.0 -> 0.6613
#
# 3. Class Priors: Recomputed class frequencies
#    class_priors           Visible-only -> Full-volume
#
# 4. Training Schedule: Extended training
#    epochs                 20 -> 40
#    decay_from_epoch       16 -> 32
# =============================================================================

# torchrun --nproc_per_node=8 tools/train.py --variant main --config configs/lowmem1_vw.json --out /scratch/$USER/PersistWorld/runs/vw_lowmem1