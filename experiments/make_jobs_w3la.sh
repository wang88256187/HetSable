#!/bin/bash
# Week-3 feasibility round 2 on 3s5z_vs_3s6z, 5 seeds, 20M steps:
#  A1 = hidden cooldowns + own last action;  A2 = A1 + stalker cooldown doubled (1.87 s -> 3.74 s).
map=3s5z_vs_3s6z
CD2="[0.61,1.07,3.74,0.86,0.5,0.59]"
H="+system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True +system.het_share_film_coef=0.0"
for v in A1 A2; do
  E="env=smax env.scenario.task_name=$map +env.hide_cooldown=True +env.last_action=True"
  [ $v = A2 ] && E="$E +env.kwargs.unit_type_weapon_cooldowns=$CD2"
  C="$E system.total_timesteps=20000000 arch.num_evaluation=20 logger.loggers.json.enabled=True logger.base_exp_path=results_w3_$v/$map"
  for s in 0 1 2 3 4; do
    echo "w3$v""__${map}__pertype_lam0__seed$s mava.systems.het_sable.anakin.het_rec_sable $C $H network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0 logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w3${v}_${map}_pertype_lam0_seed$s system.seed=$s logger.loggers.json.path=pertype_lam0_seed$s"
    echo "w3$v""__${map}__film__seed$s mava.systems.het_sable.anakin.het_rec_sable $C $H network.memory_config.type_conditioned_decay=False +system.het_share_decay_coef=0.0 system.seed=$s logger.loggers.json.path=film_seed$s"
    echo "w3$v""__${map}__sable_pad__seed$s mava.systems.sable.anakin.rec_sable $C system.seed=$s logger.loggers.json.path=sable_pad_seed$s"
  done
done
