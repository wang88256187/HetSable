"""Rebuttal controls for the dual-timescale EMA probe (paper Sec. 5.1).

The submitted probe compares FIXED shared decays (Sable's base kappas, long timescales only)
against LEARNABLE per-type decays, so "per-type" and "learnable" are confounded. These controls
separate them and address the reviewers' alternatives:

  shared_learn            no type,  shared learnable decay kappa_h*sigmoid(w_h)
  film_shared_learn       type I/O, shared learnable decay          (ebho Q2 / AI review)
  film_oracle_bank        type I/O, FIXED bank that contains alpha_A and alpha_B
                          (heads = [alpha_A, alpha_B, base_2, base_3]): Prop. 1 is evaded
                          when the shared bank already holds every type's horizon
  film_gla / gla          input-dependent (GLA-style) decay kappa_t = sigmoid(W x_t + b)
                          with / without type in I/O                 (MCH9 W6)
  full_two_sided          type I/O, kappa_{h,k} = sigmoid(b_h + w_{h,k}) (CXvV)
  *_2layer                two stacked retention blocks (residual)    (ebho / CXvV)
  sable_sep, sable_sep_learn
                          one separate type-blind network per type, fixed / learnable decay
                          (Sable-Sep; s7T4, MCH9)
plus the four submitted methods (sable_pad, hetsable_film, hetsable_decay, hetsable_full) to
check that this script reproduces tcm_results2.csv.

Same task, backbone, optimiser, steps, batch and seeds as tcm_sweep2.py. For each method we
record per-type test MSE and the learned per-type effective decay of the first block
(per-sample decay averaged over heads' min and over samples of each type; for GLA the
time-average of kappa_t). Writes tcm_controls.csv (MSE and learned decays per seed).
Capacity experiment (mode "capacity"): K=4 types with four different target horizons and
H heads (env PROBE_NHEAD, default 4). A shared decay bank can hold at most H horizons, whereas
per-type decay gives every head one horizon per type, so with H < K the shared learnable bank
should fail on some types while per-type decay should not.

Usage: python tcm_controls.py [n_seeds=8] [all|method1,method2,...] [divergence|capacity]
       PROBE_NHEAD=1 python tcm_controls.py 8 film_shared_learn,hetsable_full capacity
"""
import csv
import os
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

import tcm_probe as P

# Number of heads is a module constant of tcm_probe (read by base_kappa at call time).
P.NHEAD = int(os.environ.get("PROBE_NHEAD", P.NHEAD))
P.HEAD = P.EMBED // P.NHEAD
from tcm_sweep2 import B, STEPS, make_batch  # noqa: E402

EMBED, NHEAD, HEAD, T, WARMUP = P.EMBED, P.NHEAD, P.HEAD, P.T, P.WARMUP
CAPACITY_ALPHAS = [0.95, 0.70, 0.40, 0.15]


def logit(p):
    return jnp.log(p) - jnp.log1p(-p)


class RetentionX(nn.Module):
    """Multi-scale retention as in tcm_sweep2.MSRetentionK, with a choice of decay."""
    mode: str      # fixed | per_type | shared_learn | two_sided | oracle | gla
    n_types: int

    @nn.compact
    def __call__(self, x, type_id, oracle_k):
        b = x.shape[0]
        wq = self.param("wq", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wk = self.param("wk", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wv = self.param("wv", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wo = self.param("wo", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        q, k, v = x @ wq, x @ wk, x @ wv
        bk = P.base_kappa()
        n = jnp.arange(T)[:, None]
        m = jnp.arange(T)[None, :]
        causal = n >= m

        if self.mode == "gla":
            # Input-dependent decay per head and step; starts at the base kappas (zero W).
            g = nn.Dense(NHEAD, kernel_init=nn.initializers.zeros,
                         bias_init=lambda *_: logit(bk))(x)                  # (b,T,H)
            logk = jax.nn.log_sigmoid(g)
            c = jnp.cumsum(logk, axis=1)                                     # (b,T,H)
            # D[n,m] = prod_{j=m+1..n} kappa_j = exp(c_n - c_m)
            Dall = jnp.exp(jnp.where(causal[None, :, :, None],
                                     c[:, :, None, :] - c[:, None, :, :], -jnp.inf))
            kappa_eff = jnp.exp(logk).mean(axis=1)                           # (b,H)
            D_of = lambda h: Dall[..., h]
        else:
            if self.mode == "fixed":
                kappa = jnp.broadcast_to(bk, (b, NHEAD))
            elif self.mode == "per_type":
                w = self.param("decay_logits", lambda _, s: jnp.full(s, 3.0), (NHEAD, self.n_types))
                kappa = (bk[:, None] * jax.nn.sigmoid(w))[:, type_id].T
            elif self.mode == "shared_learn":
                w = self.param("decay_logits", lambda _, s: jnp.full(s, 3.0), (NHEAD,))
                kappa = jnp.broadcast_to(bk * jax.nn.sigmoid(w), (b, NHEAD))
            elif self.mode == "two_sided":
                bh = self.param("decay_base", lambda *_: logit(bk), (NHEAD,))
                w = self.param("decay_logits", nn.initializers.zeros, (NHEAD, self.n_types))
                kappa = jax.nn.sigmoid(bh[:, None] + w)[:, type_id].T
            elif self.mode == "oracle":
                bank = jnp.concatenate([oracle_k, bk])[:NHEAD]                # target alphas first
                kappa = jnp.broadcast_to(bank, (b, NHEAD))
            else:
                raise ValueError(self.mode)
            kappa_eff = kappa
            D_of = lambda h: jax.vmap(lambda kp: P.decay_matrix(kp, T))(kappa[:, h])

        outs = []
        for h in range(NHEAD):
            sl = slice(HEAD * h, HEAD * (h + 1))
            A = (q[:, :, sl] @ k[:, :, sl].transpose(0, 2, 1)) * D_of(h)
            outs.append(A @ v[:, :, sl])
        ret = jnp.concatenate(outs, axis=-1)
        ret = nn.GroupNorm(num_groups=NHEAD)(ret.reshape(-1, HEAD)).reshape(b, T, EMBED)
        return (jax.nn.swish(k) * ret) @ wo, kappa_eff


class ModelX(nn.Module):
    use_type: bool
    mode: str
    n_types: int
    n_layers: int = 1

    @nn.compact
    def __call__(self, feat, type_id, oracle_k):
        h = nn.Dense(EMBED)(feat)
        if self.use_type:
            h = h + nn.Embed(self.n_types, EMBED)(type_id)[:, None, :]
        # One block reproduces tcm_sweep2.ModelK exactly; extra blocks are residual.
        h, kappa = RetentionX(self.mode, self.n_types)(h, type_id, oracle_k)
        for _ in range(self.n_layers - 1):
            r, _ = RetentionX(self.mode, self.n_types)(nn.LayerNorm()(h), type_id, oracle_k)
            h = h + r
        return nn.Dense(1)(h)[..., 0], kappa


class SepModel(nn.Module):
    """Sable-Sep: one separate type-blind network per type."""
    mode: str
    n_types: int

    @nn.compact
    def __call__(self, feat, type_id, oracle_k):
        outs = [ModelX(False, self.mode, self.n_types)(feat, type_id, oracle_k)
                for _ in range(self.n_types)]
        sel = jax.nn.one_hot(type_id, self.n_types)                          # (b,K)
        pred = sum(sel[:, i, None] * outs[i][0] for i in range(self.n_types))
        kappa = sum(sel[:, i, None] * outs[i][1] for i in range(self.n_types))
        return pred, kappa


# name: (use_type, decay mode, n_layers, separate networks)
METHODS = {
    "sable_pad": (False, "fixed", 1, False),
    "hetsable_film": (True, "fixed", 1, False),
    "hetsable_decay": (False, "per_type", 1, False),
    "hetsable_full": (True, "per_type", 1, False),
    "shared_learn": (False, "shared_learn", 1, False),
    "film_shared_learn": (True, "shared_learn", 1, False),
    "film_oracle_bank": (True, "oracle", 1, False),
    "gla": (False, "gla", 1, False),
    "film_gla": (True, "gla", 1, False),
    "full_two_sided": (True, "two_sided", 1, False),
    "film_2layer": (True, "fixed", 2, False),
    "film_shared_learn_2layer": (True, "shared_learn", 2, False),
    "full_2layer": (True, "per_type", 2, False),
    "sable_sep": (False, "fixed", 1, True),
    "sable_sep_learn": (False, "shared_learn", 1, True),
}


def build_trainer(use_type, mode, n_layers, sep, n_types):
    model = SepModel(mode, n_types) if sep else ModelX(use_type, mode, n_types, n_layers)

    def single(key, alphas_arr):
        ik, sk, ek = jax.random.split(key, 3)
        feat0, tid0, _ = make_batch(ik, B, alphas_arr, n_types, False, 0.0)
        params = model.init(ik, feat0, tid0, alphas_arr)
        opt = optax.chain(optax.zero_nans(), optax.clip_by_global_norm(1.0), optax.adam(3e-3))
        opt_state = opt.init(params)

        def body(carry, _):
            params, opt_state, rng = carry
            rng, kb = jax.random.split(rng)
            feat, tid, y = make_batch(kb, B, alphas_arr, n_types, False, 0.0)

            def loss_fn(p):
                pred, _ = model.apply(p, feat, tid, alphas_arr)
                return jnp.mean((pred[:, WARMUP:] - y[:, WARMUP:]) ** 2)

            l, g = jax.value_and_grad(loss_fn)(params)
            upd, opt_state = opt.update(g, opt_state)
            return (optax.apply_updates(params, upd), opt_state, rng), l

        (params, _, _), _ = jax.lax.scan(body, (params, opt_state, sk), None, length=STEPS)
        fe, te, ye = make_batch(ek, 4000, alphas_arr, n_types, False, 0.0)
        # Evaluate in 4 chunks of 1000 to bound peak memory (same 4000 test sequences).
        chunk = lambda x: x.reshape((4, 1000) + x.shape[1:])
        pred, kappa = jax.lax.map(lambda a: model.apply(params, a[0], a[1], alphas_arr),
                                  (chunk(fe), chunk(te)))
        pred, kappa = pred.reshape((4000,) + pred.shape[2:]), kappa.reshape((4000,) + kappa.shape[2:])
        err = (pred[:, WARMUP:] - ye[:, WARMUP:]) ** 2
        mask = jnp.stack([(te == kk).astype(jnp.float32) for kk in range(n_types)])  # (K,b)
        per = (mask @ err.mean(axis=1)) / mask.sum(axis=1)
        # per-type effective decay: min over heads (the shortest horizon available), then
        # averaged over the samples of that type
        kmin = kappa.min(axis=1)
        kappa_type = (mask @ kmin) / mask.sum(axis=1)
        return jnp.mean(err), per, kappa_type

    return jax.jit(jax.vmap(single, in_axes=(0, None)))


def main():
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    names = list(METHODS) if len(sys.argv) <= 2 or sys.argv[2] == "all" else sys.argv[2].split(",")
    exp = sys.argv[3] if len(sys.argv) > 3 else "divergence"
    keys = jax.random.split(jax.random.PRNGKey(0), nseeds)   # same seeds as tcm_sweep2
    settings = ([[0.95, aB] for aB in [0.95, 0.80, 0.60, 0.40, 0.20]] if exp == "divergence"
                else [CAPACITY_ALPHAS])
    out = f"tcm_controls_{exp}_H{NHEAD}.csv"
    # Resumable: methods already in the CSV are skipped; each method is appended when done.
    done = set()
    if os.path.exists(out):
        done = {r["method"] for r in csv.DictReader(open(out))}
    for name in names:
        if name in done:
            print(f"{name}: already in {out}, skipped", flush=True)
            continue
        rows = []
        trainer = build_trainer(*METHODS[name], n_types=len(settings[0]))
        for alphas in settings:
            total, per, kap = map(np.asarray, trainer(keys, jnp.asarray(alphas, jnp.float32)))
            for s in range(nseeds):
                row = dict(experiment=exp, n_head=NHEAD, method=name, alphaB=alphas[-1], seed=s,
                           total=float(total[s]))
                for kk, a in enumerate(alphas):
                    row[f"mse_type{kk}"] = float(per[s, kk])
                    row[f"kappa_type{kk}"] = float(kap[s, kk])
                rows.append(row)
            print(f"{name:26s} H={NHEAD} alphas={alphas} mse/type="
                  f"{np.round(per.mean(0), 4).tolist()} (+-{np.round(per.std(0), 4).tolist()}) "
                  f"kappa/type={np.round(kap.mean(0), 3).tolist()}", flush=True)
        new = not os.path.exists(out)
        with open(out, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            if new:
                w.writeheader()
            w.writerows(rows)
        print(f"appended {len(rows)} rows for {name} to {out}", flush=True)


if __name__ == "__main__":
    main()
