#!/bin/bash
# Week-1 (PR resubmission) TypedRecall runs with the frozen code: two-sided capped decay, fast
# banks, NaN fix, types follow agents. Sable-Pad / MAT are unaffected by these changes and are
# reused from logs_tr. 6 methods x 10 seeds.
OUT=${1:-jobs_w1_tr.txt}; : > "$OUT"
HET=mava.systems.het_sable.anakin.het_rec_sable
C="env=typed_recall env.aggregate_rewards=False system.num_updates=1500 arch.num_evaluation=15 logger.loggers.json.enabled=True logger.base_exp_path=results_w1_tr +system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True +system.het_share_film_coef=0.0"
for s in $(seq 0 9); do
  for m in routed4 routed2 pertype_lam0 pertype_lam10 shared_tied film; do
    ck="logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w1tr_${m}_seed$s"
    case $m in
      routed4) a="network.memory_config.type_conditioned_decay=True +network.memory_config.routed_banks=4 +system.het_share_decay_coef=0.0 $ck";;
      routed2) a="network.memory_config.type_conditioned_decay=True +network.memory_config.routed_banks=2 +system.het_share_decay_coef=0.0";;
      pertype_lam0) a="network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0 $ck";;
      pertype_lam10) a="network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=10.0";;
      shared_tied) a="network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=10000.0";;
      film) a="network.memory_config.type_conditioned_decay=False +system.het_share_decay_coef=0.0";;
    esac
    echo "w1tr__${m}__seed$s $HET $C system.seed=$s logger.loggers.json.path=${m}_seed$s $a" >> "$OUT"
  done
done
wc -l "$OUT"
