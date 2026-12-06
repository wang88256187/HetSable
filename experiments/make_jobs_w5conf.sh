#!/bin/bash
# Confirmatory run (fixed before launch, 12/06): TypedRecall cue_prob 0.1, 1 head, fresh seeds 20-39,
# 3000 updates (2x the capacity run, to reduce the "never learns to use memory" mode).
# Primary comparison: per-type decay (lambda=0) vs shared learnable decay (lambda=1e4), P(a>b) and mean diff.
# FiLM-only (fixed decay) as reference. Checkpoints of per-type and shared runs for the kappa readout.
H="+system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True +system.het_share_film_coef=0.0"
C="env=typed_recall env.aggregate_rewards=False env.kwargs.cue_prob=0.1 network.net_config.n_head=1 system.num_updates=3000 arch.num_evaluation=30 logger.loggers.json.enabled=True logger.base_exp_path=results_w5_conf $H"
for s in $(seq 20 39); do
  for m in pertype_lam0 shared_tied film; do
    case $m in
      pertype_lam0) X="network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0 logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w5conf_${m}_seed$s";;
      shared_tied)  X="network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=10000.0 logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w5conf_${m}_seed$s";;
      film)         X="network.memory_config.type_conditioned_decay=False +system.het_share_decay_coef=0.0";;
    esac
    echo "w5conf__${m}__seed$s mava.systems.het_sable.anakin.het_rec_sable $C $X system.seed=$s logger.loggers.json.path=${m}_seed$s"
  done
done
