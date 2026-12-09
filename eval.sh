# basic activations
# conda activate /scratch/$USER/envs/persistworld
# export PERSISTWORLD_DATA=/scratch/$USER/PersistWorld/data

# quick debug eval with pretrained models: same setting, but only the first val scene
# python tools/evaluate.py eval --ckpt checkpoints/persistworld_main.pt --horizons 1,2,3,4,5,6,7,8 --scenes 1 --out results/debug.json

# eval with retrained models: eval_run <exp name>, 8 GPUs, epoch_20
eval_run() {
  local EXP=$1
  local CKPT=/scratch/$USER/PersistWorld/runs/$EXP/epoch_20.pt
  for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$i python tools/evaluate.py eval --ckpt $CKPT \
        --shard $i/8 --out results/$EXP.shard$i.json &
  done; wait
  python tools/evaluate.py merge --out results/$EXP.json results/$EXP.shard*.json
}

# eval_run main_lowmem3
eval_run main_lowmem1
