# Eval along non-GT future poses (paper App. E, Tab. 12): gt | cv (constant velocity) | file (BEV-Planner)
# conda activate /scratch/$USER/envs/persistworld
# export PERSISTWORLD_DATA=/scratch/$USER/PersistWorld/data
# Planner file: see ../PLANNER_TRAJ_PLAN.md (section 0)

# usage: eval_traj <ckpt> <tag> <gt|cv|file> [traj_file] [both|evolver|reader]
#   8 GPUs, horizons 1-3 s
#   last arg: which module gets the planner poses (other keeps GT); default both
eval_traj() {
  local CKPT=$1 TAG=$2 TRAJ=$3 FILE=${4:-} PART=${5:-both}
  for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$i python tools/evaluate.py eval --ckpt $CKPT --horizons 1,2,3 \
        --traj $TRAJ ${FILE:+--traj-file $FILE} --pred-pose-in $PART --shard $i/8 --out results/$TAG.shard$i.json &
  done; wait
  python tools/evaluate.py merge --out results/$TAG.json results/$TAG.shard*.json
}

# quick check, 1 scene, 1 GPU:
# python tools/evaluate.py eval --ckpt checkpoints/persistworld_main.pt --horizons 1,2,3 --scenes 1 --traj cv --out results/debug_cv.json

PLAN=/scratch/$USER/PersistWorld/data/pred_trajs.json

# Trained on visible voxels only (paper main model)
# eval_traj checkpoints/persistworld_main.pt main_gt  gt
# eval_traj checkpoints/persistworld_main.pt main_cv  cv
# eval_traj checkpoints/persistworld_main.pt main_bev file $PLAN

# Trained on full volume (visibility-weighted)
# eval_traj checkpoints/persistworld_fullgrid_e38.pt vw_gt  gt
# eval_traj checkpoints/persistworld_fullgrid_e38.pt vw_cv  cv
# eval_traj checkpoints/persistworld_fullgrid_e38.pt vw_bev file $PLAN

# Trained on full volume (visibility-weighted), planner debug, only Evolver or Reader gets the planner poses
# eval_traj checkpoints/persistworld_fullgrid_e38.pt vw_bev_evolver file $PLAN evolver   # planner in Evolver only
# eval_traj checkpoints/persistworld_fullgrid_e38.pt vw_bev_reader  file $PLAN reader    # planner in Reader only

# Retrained by us, full volume (visibility-weighted), configs/lowmem1_vw.json, epoch 40
RETRAIN_VW=/scratch/$USER/PersistWorld/runs/vw_lowmem1/epoch_40.pt
# eval_traj $RETRAIN_VW retrain_vw_gt  gt
# eval_traj $RETRAIN_VW retrain_vw_cv  cv
# eval_traj $RETRAIN_VW retrain_vw_bev file $PLAN