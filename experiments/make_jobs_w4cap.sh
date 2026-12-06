#!/bin/bash
# Capacity test in RL (TypedRecall, 4 types with horizons [1,3,8,20], 8 agents), 20 seeds:
#   c01_h1: cue_prob 0.1 (long horizons actually needed), 1 head  -> theory: per-type > shared-learnable
#   c01_h4: cue_prob 0.1, 4 heads                               -> theory: the gap closes (H >= #timescales)
#   c03_h1: original TypedRecall (cue_prob 0.3), 1 head, 20 seeds (was 10)
# Methods: per-type decay (lambda=0), shared learnable decay (lambda=1e4, decays tied across types),
# FiLM-only with fixed decay (c01_h1 only). Per-type and shared checkpoints are saved for the kappa readout.
H="+system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True +system.het_share_film_coef=0.0"
for c in c01_h1 c01_h4 c03_h1; do
  case $c in
    c01_h1) E="env.kwargs.cue_prob=0.1 network.net_config.n_head=1"; M="pertype_lam0 shared_tied film";;
    c01_h4) E="env.kwargs.cue_prob=0.1 network.net_config.n_head=4"; M="pertype_lam0 shared_tied";;
    c03_h1) E="env.kwargs.cue_prob=0.3 network.net_config.n_head=1"; M="pertype_lam0 shared_tied";;
  esac
  C="env=typed_recall env.aggregate_rewards=False $E system.num_updates=1500 arch.num_evaluation=15 logger.loggers.json.enabled=True logger.base_exp_path=results_w4_cap/$c $H"
  for s in $(seq 0 19); do
    for m in $M; do
      case $m in
        pertype_lam0) X="network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0 logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w4cap_${c}_${m}_seed$s";;
        shared_tied)  X="network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=10000.0 logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w4cap_${c}_${m}_seed$s";;
        film)         X="network.memory_config.type_conditioned_decay=False +system.het_share_decay_coef=0.0";;
      esac
      echo "w4cap__${c}__${m}__seed$s mava.systems.het_sable.anakin.het_rec_sable $C $X system.seed=$s logger.loggers.json.path=${m}_seed$s"
    done
  done
done
