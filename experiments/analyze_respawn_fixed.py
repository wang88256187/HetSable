"""Compare HeteroLBF-respawn results before / after the agent-shuffle type fix, and read the
learned per-type decays off the fixed runs' checkpoints. Run from the repository root.

Same statistics as analyze_respawn_fov.py: IQM of final absolute-metric episode return, and
probability of improvement with a 5000-resample bootstrap 95% CI.
"""
import json
import sys
from pathlib import Path

import numpy as np

RNG = np.random.default_rng(0)
M = Path("Mava")
OLD = {  # level -> {method: json dir} (pre-fix; Sable-Pad is unaffected by the fix)
    "extreme": {"hetsable": M / "results_respawn/json", "hetsable_film": M / "results_respawn/json",
                "sable_pad": M / "results_respawn/json",
                "hetsable_sharedecay": M / "results_respawn_sharedecay/json"},
    "mid": {m: M / "results_respawn_fov/mid/json" for m in ("hetsable", "hetsable_film", "sable_pad")},
    "homo": {m: M / "results_respawn_fov/homo/json" for m in ("hetsable", "hetsable_film", "sable_pad")},
}
NEW = {lvl: M / f"results_fix/respawn_{lvl}/json" for lvl in OLD}
NEW_METHODS = ["hetsable", "hetsable_lam0", "hetsable_film", "hetsable_sharedecay", "sable_pad"]


def leaf(d):
    while isinstance(d, dict) and "absolute_metrics" not in d:
        d = d[next(iter(d))]
    return d


def returns(json_dir, method):
    out = []
    for d in sorted(Path(json_dir).glob(f"{method}_seed*")):
        p = d / "metrics.json"
        # glob "hetsable_seed*" must not pick up hetsable_lam0 etc.: exact prefix check
        if not p.exists() or not d.name[len(method):].startswith("_seed"):
            continue
        try:
            am = leaf(json.load(open(p)))["absolute_metrics"]
        except (KeyError, json.JSONDecodeError, StopIteration):
            continue
        key = next((c for c in ("mean_episode_return", "episode_return") if c in am), None)
        if key:
            out.append(float(np.mean(am[key])))
    return np.array(out)


def iqm(v):
    v = np.sort(v); k = len(v) // 4
    return v[k:len(v) - k].mean() if len(v) >= 4 else (v.mean() if len(v) else np.nan)


def prob_improve(a, b):
    if len(a) == 0 or len(b) == 0:
        return (np.nan, np.nan, np.nan)
    pt = lambda aa, bb: (aa[:, None] > bb[None, :]).mean() + 0.5 * (aa[:, None] == bb[None, :]).mean()
    boots = [pt(a[RNG.integers(0, len(a), len(a))], b[RNG.integers(0, len(b), len(b))])
             for _ in range(5000)]
    return float(pt(a, b)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fmt_p(p):
    sig = " *" if p[1] > 0.5 or p[2] < 0.5 else ""
    return f"{p[0]:.2f} [{p[1]:.2f},{p[2]:.2f}]{sig}"


def returns_table():
    for lvl in ("extreme", "mid", "homo"):
        old = {m: returns(d, m) for m, d in OLD[lvl].items()}
        new = {m: returns(NEW[lvl], m) for m in NEW_METHODS}
        # Prefer the Sable-Pad runs from the same batch as the fixed runs (round 2), if present.
        pad = new["sable_pad"] if len(new["sable_pad"]) else old["sable_pad"]
        print(f"\n===== respawn, FOV {lvl} =====")
        print(f"  {'method':<22}{'OLD n':>6}{'OLD IQM':>9}{'NEW n':>7}{'NEW IQM':>9}")
        for m in NEW_METHODS:
            o = old.get(m, np.array([])); n = new.get(m, np.array([]))
            print(f"  {m:<22}{len(o):>6}{iqm(o):>9.3f}{len(n):>7}{iqm(n):>9.3f}")
        pairs = [("hetsable", "hetsable_film"), ("hetsable", "sable_pad"),
                 ("hetsable", "hetsable_sharedecay"), ("hetsable_lam0", "hetsable_film"),
                 ("hetsable_lam0", "sable_pad"), ("hetsable_lam0", "hetsable"),
                 ("hetsable_film", "sable_pad")]
        print(f"  {'P(a > b)':<38}{'OLD':>22}{'NEW':>24}")
        for a, b in pairs:
            oa, ob = old.get(a, np.array([])), old.get(b, np.array([]))
            na = new.get(a, np.array([]))
            nb = pad if b == "sable_pad" else new.get(b, np.array([]))
            if len(na) == 0 and len(oa) == 0:
                continue
            print(f"  P({a} > {b}){'':<{max(0, 31 - len(a) - len(b))}}"
                  f"{fmt_p(prob_improve(oa, ob)):>22}{fmt_p(prob_improve(na, nb)):>24}")
    print("\n  (* = 95% CI excludes 0.5)")


def kappa_table():
    try:
        import jax
        import jax.monitoring
        if not hasattr(jax.monitoring, "record_scalar"):
            jax.monitoring.record_scalar = lambda *a, **k: None
        import orbax.checkpoint
    except ImportError as e:
        print("skip kappa:", e); return
    root = M / "checkpoints/het_rec_sable"
    print("\n===== learned per-type decay kappa_{h,k} (fixed runs; type 0 = scout, 1 = heavy) =====")
    rows = {}
    for d in sorted(root.glob("fix_*")):
        mngr = orbax.checkpoint.CheckpointManager(
            d.resolve(), checkpointers=orbax.checkpoint.PyTreeCheckpointer())
        step = mngr.latest_step()
        if step is None:
            continue
        tree = mngr.restore(step)
        found = []

        def find(t):
            if isinstance(t, dict):
                for k, v in t.items():
                    found.append(np.asarray(v)) if k == "decay_type_logits" else find(v)
        find(tree)
        if not found:
            continue
        w = found[0].reshape(found[0].shape[-2], found[0].shape[-1])  # (n_head, n_types)
        n_head = w.shape[0]
        base = 0.8 * (1 - np.exp(np.linspace(np.log(1 / 32), np.log(1 / 512), n_head)))
        kappa = base[:, None] / (1 + np.exp(-w))
        name = d.name[len("fix_"):].rsplit("_seed", 1)[0]
        rows.setdefault(name, []).append(kappa)
    for name, ks in sorted(rows.items()):
        k = np.stack(ks)  # (seeds, n_head, n_types)
        gap = k[..., 1] - k[..., 0]
        print(f"  {name:<32} n={len(ks):>2}  kappa(scout)={k[..., 0].mean():.3f}±{k[..., 0].std():.3f}"
              f"  kappa(heavy)={k[..., 1].mean():.3f}±{k[..., 1].std():.3f}"
              f"  heavy-scout={gap.mean():+.3f} (seeds with heavy<scout: {(gap < 0).mean():.0%})"
              f"  base={base.mean():.3f}")


if __name__ == "__main__":
    returns_table()
    if "--no-kappa" not in sys.argv:
        kappa_table()
