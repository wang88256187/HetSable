#!/bin/bash
# Week-3 candidate B feasibility: Latency-LBF (HeteroLBF extreme, respawn) with heavy delay D in {4, 8}
# and scouts delay 0; pending queue visible (control, Markov) vs hidden (needs memory of D steps).
# 3 methods x 4 conditions x 5 seeds = 60 jobs. Per-type checkpoints are saved for kappa/truncation.
H="+system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True +system.het_share_film_coef=0.0"
for D in 4 8; do
  for q in vis hid; do
    [ $q = vis ] && QV=True || QV=False
    c=d${D}_$q
    E="env=hetero_lbf env.heterogeneity.type_fov=[10.0,1.0] env.heterogeneity.food_respawn=True +env.heterogeneity.type_delay=[0,$D] +env.heterogeneity.queue_visible=$QV"
    C="$E system.num_updates=800 arch.num_evaluation=20 logger.loggers.json.enabled=True logger.base_exp_path=results_w3_lat/$c"
    for s in 0 1 2 3 4; do
      echo "w3lat__${c}__pertype_lam0__seed$s mava.systems.het_sable.anakin.het_rec_sable $C $H network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0 logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w3lat_${c}_pertype_lam0_seed$s system.seed=$s logger.loggers.json.path=pertype_lam0_seed$s"
      echo "w3lat__${c}__film__seed$s mava.systems.het_sable.anakin.het_rec_sable $C $H network.memory_config.type_conditioned_decay=False +system.het_share_decay_coef=0.0 system.seed=$s logger.loggers.json.path=film_seed$s"
      echo "w3lat__${c}__sable_pad__seed$s mava.systems.sable.anakin.rec_sable $C system.seed=$s logger.loggers.json.path=sable_pad_seed$s"
    done
  done
done
