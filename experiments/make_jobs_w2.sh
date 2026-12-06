#!/bin/bash
# Week-2 (PR resubmission) runs with the frozen code, in priority order:
#  1. Sable-Sep (one type-blind Sable per type, fixed decays) on TypedRecall (10 seeds) and
#     HeteroLBF-respawn extreme FOV (16 seeds), same settings as the week-1 runs.
#  2. SMAX heterogeneous maps 2s3z, 3s5z, 3s5z_vs_3s6z at Sable's 20M-step budget, 10 seeds:
#     per-type decay (lambda 0, checkpointed for the kappa readout), FiLM only, Sable-Sep,
#     Sable-Pad (vanilla rec_sable; 3s5z reused from results_fixB/smax20M).
OUT=${1:-jobs_w2.txt}; : > "$OUT"
HET=mava.systems.het_sable.anakin.het_rec_sable
SEP="+network.sable_sep=True network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0"
COMMON="+system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True +system.het_share_film_coef=0.0"
TR="env=typed_recall env.aggregate_rewards=False system.num_updates=1500 arch.num_evaluation=15 logger.loggers.json.enabled=True logger.base_exp_path=results_w1_tr $COMMON"
for s in $(seq 0 9); do
  echo "w2tr__sable_sep__seed$s $HET $TR system.seed=$s logger.loggers.json.path=sable_sep_seed$s $SEP" >> "$OUT"
done
LBF="env=hetero_lbf env.heterogeneity.type_fov=[10.0,1.0] env.heterogeneity.food_respawn=True system.num_updates=800 arch.num_evaluation=20 logger.loggers.json.enabled=True logger.base_exp_path=results_w1_lbf/respawn_extreme $COMMON"
for s in $(seq 0 15); do
  echo "w2lbf__extreme__sable_sep__seed$s $HET $LBF system.seed=$s logger.loggers.json.path=sable_sep_seed$s $SEP" >> "$OUT"
done
for s in $(seq 0 9); do
  for map in 3s5z_vs_3s6z 2s3z 3s5z; do
    SM="env=smax env.scenario.task_name=$map system.total_timesteps=20000000 arch.num_evaluation=20 logger.loggers.json.enabled=True logger.base_exp_path=results_w2_smax/$map"
    for m in pertype_lam0 film sable_sep sable_pad; do
      [ "$map" = 3s5z ] && [ "$m" = sable_pad ] && continue
      case $m in
        pertype_lam0) a="$HET $SM $COMMON network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0 logger.checkpointing.save_model=True logger.checkpointing.save_args.checkpoint_uid=w2smax_${map}_pertype_lam0_seed$s";;
        film) a="$HET $SM $COMMON network.memory_config.type_conditioned_decay=False +system.het_share_decay_coef=0.0";;
        sable_sep) a="$HET $SM $COMMON $SEP";;
        sable_pad) a="mava.systems.sable.anakin.rec_sable $SM";;
      esac
      echo "w2smax__${map}__${m}__seed$s $a system.seed=$s logger.loggers.json.path=${m}_seed$s" >> "$OUT"
    done
  done
done
wc -l "$OUT"
