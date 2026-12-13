# Tab. 3 ablations (train + eval). Uncomment ONE line at a time; run in tmux on a GPU node.
# conda activate /scratch/$USER/envs/persistworld
# export PERSISTWORLD_DATA=/scratch/$USER/PersistWorld/data

CFG=configs/lowmem1.json   # 24 GB cards; use configs/lowmem3.json on 48 GB cards
RUNS=/scratch/$USER/PersistWorld/runs

# ---------------- train (20 epochs, resumes from last.pt if --out exists) ----------------
# Ego-centric state
# torchrun --nproc_per_node=8 tools/train.py --variant abl_ego_state      --config $CFG --out $RUNS/abl_ego_state

# Frozen encoder
# torchrun --nproc_per_node=8 tools/train.py --variant abl_frozen_encoder --config $CFG --out $RUNS/abl_frozen_encoder

# No Evolver
# torchrun --nproc_per_node=8 tools/train.py --variant abl_no_evolver     --config $CFG --out $RUNS/abl_no_evolver

# Train on full volume (same as SparseWorld-TC); test on visible (default) and on full volume (fullvol)
# torchrun --nproc_per_node=8 tools/train.py --variant abl_train_fullvol  --config $CFG --out $RUNS/abl_train_fullvol


# (Reminder: connect this use to maintain memory)
# && python /data3/$USER/Occ_Projects/debug_run.py



# ---------------- eval (1-3 s, 8 GPUs sharded) ----------------
# eval_abl <run> [visible|fullvol]   (checkpoint $RUNS/<run>/epoch_20.pt; variant read from its config.json)
eval_abl() {
  local R=$1
  local P=${2:-visible}
  local CKPT=$RUNS/$R/epoch_20.pt
  local V=$(python -c "import json; print(json.load(open('$RUNS/$R/config.json'))['variant'])")
  local TAG=${R}_test_$P
  local PROTO=$P
  [ "$P" = visible ] && PROTO=camera
  for i in 0 1 2 3 4 5 6 7; do
    CUDA_VISIBLE_DEVICES=$i python tools/evaluate.py eval --variant $V --ckpt $CKPT --protocol $PROTO \
        --horizons 1,2,3 --shard $i/8 --out results/$TAG.shard$i.json &
  done; wait
  python tools/evaluate.py merge --out results/$TAG.json results/$TAG.shard*.json
}

# Tab. 3 ablations (train visible, test visible)
# eval_abl abl_ego_state
# eval_abl abl_frozen_encoder
# eval_abl abl_no_evolver

# Train/test volume: 4 combinations
# eval_abl  main_lowmem1       visible   # 1. train visible, test visible (default)
# eval_abl  main_lowmem1       fullvol   # 2. train visible, test full
# eval_abl  abl_train_fullvol  visible   # 3. train full,    test visible
# eval_abl  abl_train_fullvol  fullvol   # 4. train full,    test full