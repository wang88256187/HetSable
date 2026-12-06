# HetSable: type-conditioned retention for heterogeneous memory horizons in MARL

Code for the paper *Type-Conditioned Retention for Heterogeneous Memory Horizons in Multi-Agent
Reinforcement Learning* (submitted to Pattern Recognition).

HetSable extends the retention-based multi-agent sequence model Sable with **per-type decay**:
every retention head keeps one decay bank per agent type, with time constants
κ = 0.99 · σ(b_h + w_{h,g}). A soft-sharing penalty λ_κ interpolates between per-type decay
(λ_κ = 0) and one learnable decay shared by all types (large λ_κ). The chunkwise–recurrent
equivalence of retention and a recurrent state that does not grow with the number of agents are
kept. The repository also contains the diagnostics used in the paper (decay readout and per-type
memory truncation), the TypedRecall task and the other environment wrappers, and every script
that produced the reported numbers.

## Layout

```
Mava/          Modified copy of instadeepai/Mava at commit e1cc61d (Apache-2.0); see NOTICE
  mava/networks/het_retention.py        per-type decay banks, soft sharing, memory routing
  mava/networks/het_sable_network.py    HetSable network (FiLM type conditioning + per-type decay)
  mava/networks/sable_sep_network.py    Sable-Sep baseline (one type-blind Sable per type)
  mava/networks/het_mixed_network.py    mixed-modality variant
  mava/systems/het_sable/anakin/        training systems (het_rec_sable.py, het_ff_sable.py)
  mava/utils/heterogeneity.py           type labels, type-preserving agent shuffles
  mava/wrappers/typed_recall.py         TypedRecall (type-dependent recall horizons)
  mava/wrappers/het_lbf.py              HeteroLBF (scouts and heavies with different FOV)
  mava/wrappers/latency_lbf.py          LBF with delayed actions (Appendix C)
  mava/wrappers/smax_hide_cooldown.py   SMAX with hidden weapon cooldowns (Appendix C)
  mava/configs/                         configs for the systems, networks and environments above
experiments/   job lists, launch queue, analysis and diagnostic scripts (see below)
  probe/       supervised decay probe (Appendix E)
  tests/       unit tests and consistency checks
requirements-frozen.txt   exact package versions used for all runs (Python 3.12.3)
```

## Installation

Tested on Linux with CUDA 12 GPUs (RTX 4090), Python 3.12.3, JAX 0.5.3.

```bash
python3.12 -m venv venv && source venv/bin/activate
pip install -r requirements-frozen.txt
pip install -e Mava --no-deps
```

## Running

All MARL runs go through `experiments/run_with_shim.py` (it patches the `jax.monitoring` API
expected by the installed orbax) and are started from `Mava/` with Hydra overrides, e.g. one
TypedRecall run of per-type decay:

```bash
cd Mava
python ../experiments/run_with_shim.py mava.systems.het_sable.anakin.het_rec_sable \
  env=typed_recall env.aggregate_rewards=False env.kwargs.cue_prob=0.1 \
  network.net_config.n_head=1 system.num_updates=3000 \
  network.memory_config.type_conditioned_decay=True +system.het_share_decay_coef=0.0 \
  +system.agent_shuffle=full_typed +network.memory_config.two_sided_decay=True \
  +system.het_share_film_coef=0.0 system.seed=20
```

Each `experiments/make_jobs_*.sh` prints the job list of one experiment (one line per run:
name, module, overrides). `experiments/run_queue.sh JOBS_FILE LOG_DIR [PER_GPU]` runs such a
list on all visible GPUs (set `NGPU`), skips completed runs and can be resumed. The
`chain_*_diag.sh` scripts wait for a queue and then run the diagnostics on its checkpoints.

The scripts find the repository root automatically (the nearest parent directory that holds
`Mava/`); set `HETSABLE_HOME` to override it and `PY` to choose the Python interpreter.
Analysis scripts are run from the repository root.

### Paper section → scripts

| Paper | Jobs | Analysis / diagnostics |
|---|---|---|
| TypedRecall, main comparison | `make_jobs_w1_tr.sh` | `analyze_w1_tr.py` |
| Capacity test in RL (first run) | `make_jobs_w4cap.sh`, `chain_w4cap_diag.sh` | `analyze_w4cap.py` |
| Capacity test in RL (confirmatory run) | `make_jobs_w5conf.sh`, `chain_w5conf_diag.sh` | `analyze_w5conf.py` |
| HeteroLBF | `make_jobs_w1_lbf.sh`, `chain_w1_trunc.sh` | `analyze_w1_lbf.py`, `analyze_respawn_fixed.py` |
| SMAX (2s3z, 3s5z, 3s5z_vs_3s6z), Sable-Sep | `make_jobs_w2.sh`, `chain_w2_smax_diag.sh` | `analyze_w2_smax.py` |
| Decay readout (learned time constants) | – | `kappa_readout.py` |
| Per-type truncation test | – | `trunc_eval_gen.py`, `analyze_trunc_gen.py` |
| Capacity bound (Proposition, bound table) | – | `capacity_bound.py` |
| Cost vs. number of types and number of agents (Appendix B) | `bench_idle.sh` (runs `bench_types.py`, `bench_n.py`) | `summarize_bench_idle.py` |
| Appendix H: mixed discrete/continuous team | `mixed_ppo_seeds.py` (uses `sequential_mixed_demo.py`) | `summarize_bench_idle.py` |
| Appendix C: SMAX with hidden cooldowns | `make_jobs_w3hc.sh`, `make_jobs_w3la.sh`, `chain_w3hc_diag.sh`, `chain_w3la_diag.sh` | `analyze_w3hc.py` |
| Appendix C: LBF with delayed actions | `make_jobs_w3lat.sh`, `chain_w3lat_diag.sh` | `analyze_w3lat.py` |
| Appendix D: memory routing | `routed*` runs in `make_jobs_w1_tr.sh`, `make_jobs_w1_lbf.sh` | `w1_tr_route.py`, `w1_lbf_route.py` |
| Appendix E: supervised decay probe | `probe/run_probe_fixed.sh` | `probe/tcm_*.py`, `probe/analyze_probe_controls.py` |

All statistics are interquartile means and probabilities of improvement with 5000-resample
percentile-bootstrap 95% confidence intervals.

## Tests

Each file in `experiments/tests/` is a standalone script, run from `Mava/`:

```bash
cd Mava
for f in ../experiments/tests/*.py; do PYTHONPATH=. python "$f" || echo "FAILED: $f"; done
```

The tests check chunkwise–recurrent equivalence of the per-type retention, soft sharing,
routing, Sable-Sep, the environment wrappers, and that agent shuffles preserve type labels.

## License

Apache License 2.0 (see `LICENSE`). `Mava/` is a modified copy of
[instadeepai/Mava](https://github.com/instadeepai/Mava), also Apache-2.0; see `NOTICE`.
