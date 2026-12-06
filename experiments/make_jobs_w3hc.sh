#!/bin/bash
# Week-3 feasibility: SMAX with hidden weapon cooldowns (SMAX-HC), 3s5z_vs_3s6z, 5 seeds, 20M steps.
# Visible-cooldown counterparts (same seeds) are in results_w2_smax/3s5z_vs_3s6z.
map=3s5z_vs_3s6z
C="env=smax env.scenario.task_name=$map +env.hide_cooldown=True system.total_timesteps=20000000 arch.num_evaluation=20 logger.loggers.json.enabled=True logger.base_exp_path=results_w3_hc/$map"
H="+system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True +system.het_share_film_coef=0.0"
for s in 0 1 2 3 4; do
  echo "w3hc__${map}__pertype_lam0__seed$s mava.systems.het_sable.anakin.het_rec_sable $C $H network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0 logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w3hc_${map}_pertype_lam0_seed$s system.seed=$s logger.loggers.json.path=pertype_lam0_seed$s"
  echo "w3hc__${map}__film__seed$s mava.systems.het_sable.anakin.het_rec_sable $C $H network.memory_config.type_conditioned_decay=False +system.het_share_decay_coef=0.0 system.seed=$s logger.loggers.json.path=film_seed$s"
  echo "w3hc__${map}__sable_pad__seed$s mava.systems.sable.anakin.rec_sable $C system.seed=$s logger.loggers.json.path=sable_pad_seed$s"
done
