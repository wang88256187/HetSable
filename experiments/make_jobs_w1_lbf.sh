#!/bin/bash
# Week-1 HeteroLBF (food respawn) with the frozen code. Phase 1: extreme FOV [10,1], 5 methods x
# 16 seeds (checkpoints for the truncation test). Phase 2: homo [4,4] / mid [8,2], per-type
# (lambda=10) + FiLM x 16 seeds. Sable-Pad (vanilla Sable, untouched) is reused from results_respawn*.
OUT=${1:-jobs_w1_lbf.txt}; : > "$OUT"
HET=mava.systems.het_sable.anakin.het_rec_sable
args_for() {
  case $1 in
    pertype_lam10) echo "network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=10.0";;
    pertype_lam0)  echo "network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0";;
    shared_tied)   echo "network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=10000.0";;
    routed2)       echo "network.memory_config.type_conditioned_decay=True +network.memory_config.routed_banks=2 +system.het_share_decay_coef=0.0";;
    film)          echo "network.memory_config.type_conditioned_decay=False +system.het_share_decay_coef=0.0";;
  esac
}
emit() {  # div fov method seed
  local ck="logger.checkpointing.save_model=False"
  [ "$3" != film ] && ck="logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w1lbf_$1_$3_seed$4"
  echo "w1lbf__$1__$3__seed$4 $HET env=hetero_lbf env.heterogeneity.type_fov=$2 env.heterogeneity.food_respawn=True system.num_updates=800 arch.num_evaluation=20 system.seed=$4 logger.base_exp_path=results_w1_lbf/respawn_$1 logger.loggers.json.enabled=True logger.loggers.json.path=$3_seed$4 +system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True +system.het_share_film_coef=0.0 $ck $(args_for $3)" >> "$OUT"
}
for s in $(seq 0 15); do for m in pertype_lam10 pertype_lam0 film shared_tied routed2; do emit extreme [10.0,1.0] $m $s; done; done
for s in $(seq 0 15); do for d in 'homo [4.0,4.0]' 'mid [8.0,2.0]'; do set -- $d; for m in pertype_lam10 film; do emit $1 $2 $m $s; done; done; done
wc -l "$OUT"
