# Distance-wise IoU (0-10, 10-20, 20-30, 30-40 m)
# conda activate /scratch/$USER/envs/persistworld
# export PERSISTWORLD_DATA=/scratch/$USER/PersistWorld/data
# bash eval_range.sh

# usage: eval_range <ckpt> <tag>   8 GPUs, GT trajectory, horizons 1-3 s, then prints the distance table
eval_range() {
  local CKPT=$1 TAG=$2
  for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$i python tools/evaluate.py eval --ckpt $CKPT --horizons 1,2,3 \
        --shard $i/8 --out results/$TAG.shard$i.json &
  done; wait
  python tools/evaluate.py merge --out results/$TAG.json results/$TAG.shard*.json &&
  python tools/range_table.py results/$TAG.json
}

# Original checkpoint, reference radial IoU: 77.48, 67.17, 67.04, 66.68
# eval_range checkpoints/persistworld_main.pt main_gt_range

# Visibility-weighted, after the reference matches
eval_range checkpoints/persistworld_fullgrid_e38.pt vw_gt_range