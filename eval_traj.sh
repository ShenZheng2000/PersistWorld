# Eval along non-GT future poses (paper App. E, Tab. 12): gt | cv (constant velocity) | file (BEV-Planner)
# conda activate /scratch/$USER/envs/persistworld
# export PERSISTWORLD_DATA=/scratch/$USER/PersistWorld/data
# Planner file: see ../PLANNER_TRAJ_PLAN.md (section 0)

# usage: eval_traj <ckpt> <tag> <gt|cv|file> [traj_file]   8 GPUs, horizons 1-3 s
eval_traj() {
  local CKPT=$1 TAG=$2 TRAJ=$3 FILE=${4:-}
  for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$i python tools/evaluate.py eval --ckpt $CKPT --horizons 1,2,3 \
        --traj $TRAJ ${FILE:+--traj-file $FILE} --shard $i/8 --out results/$TAG.shard$i.json &
  done; wait
  python tools/evaluate.py merge --out results/$TAG.json results/$TAG.shard*.json
}

# quick check, 1 scene, 1 GPU:
# python tools/evaluate.py eval --ckpt checkpoints/persistworld_main.pt --horizons 1,2,3 --scenes 1 --traj cv --out results/debug_cv.json

# NOTE: linear velocity unable to debug. 
# eval_traj checkpoints/persistworld_main.pt main_gt  gt
# eval_traj checkpoints/persistworld_main.pt main_cv  cv  
# eval_traj checkpoints/persistworld_main.pt main_bev file /scratch/$USER/PersistWorld/data/pred_trajs.json