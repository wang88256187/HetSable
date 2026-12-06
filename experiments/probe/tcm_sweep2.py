"""Paper-v2 probe sweep: adds the decay-only ablation (Sec 4.2 without Sec 4.1) and
records the learned per-type decays kappa_{h,k} of the trained models.

Methods (2x2 over {type in I/O} x {per-type decay}):
  sable_pad      : no type info,           shared decay
  hetsable_film  : type embedding in I/O,  shared decay      (4.1 only)
  hetsable_decay : no type in I/O,         per-type decay    (4.2 only)
  hetsable_full  : type embedding in I/O,  per-type decay    (4.1 + 4.2)

Axes kept from tcm_sweep.py: (1) divergence sweep (K=2, alpha_B swept) and
(2) recoverability (type appended as an input feature, noise in {0, 0.5}).

Compared to tcm_sweep.py the optimiser chain adds a NaN-grad guard
(optax.zero_nans) which skips the rare exploding step at extreme divergence
(kappa driven toward 0) instead of poisoning the run; healthy steps are
identical to the previous protocol.

Writes tcm_results2.csv and learned_kappa.csv.
"""
import csv
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

import tcm_probe as P  # EMBED, NHEAD, HEAD, T, WARMUP, base_kappa, decay_matrix

EMBED, NHEAD, HEAD, T, WARMUP = P.EMBED, P.NHEAD, P.HEAD, P.T, P.WARMUP
STEPS = 2000
B = 256


def make_batch(key, b, alphas_arr, n_types, append_type, type_noise):
    kx, kt, kn = jax.random.split(key, 3)
    x = jax.random.normal(kx, (b, T))
    type_id = jax.random.randint(kt, (b,), 0, n_types)

    def ema(alpha, xs):
        def step(c, xt):
            c = alpha * c + (1 - alpha) * xt
            return c, c
        _, ys = jax.lax.scan(step, 0.0, xs)
        return ys

    alphas = alphas_arr[type_id]
    y = jax.vmap(ema)(alphas, x)
    if append_type:
        flip = jax.random.uniform(kn, (b,)) < type_noise
        rand_t = jax.random.randint(jax.random.fold_in(kn, 1), (b,), 0, n_types)
        obs_t = jnp.where(flip, rand_t, type_id)
        onehot = jax.nn.one_hot(obs_t, n_types)
        feat = jnp.concatenate([x[..., None],
                                jnp.broadcast_to(onehot[:, None, :], (b, T, n_types))], -1)
    else:
        feat = x[..., None]
    return feat, type_id, y


class MSRetentionK(nn.Module):
    per_type: bool
    n_types: int

    @nn.compact
    def __call__(self, x, type_id):
        b = x.shape[0]
        wq = self.param("wq", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wk = self.param("wk", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wv = self.param("wv", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wo = self.param("wo", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        q, k, v = x @ wq, x @ wk, x @ wv
        bk = P.base_kappa()
        if self.per_type:
            w = self.param("decay_logits", lambda _, s: jnp.full(s, 3.0),
                           (NHEAD, self.n_types))
            kappa_hk = bk[:, None] * jax.nn.sigmoid(w)
            kappa = kappa_hk[:, type_id].T
        else:
            kappa = jnp.broadcast_to(bk, (b, NHEAD))
        outs = []
        for h in range(NHEAD):
            sl = slice(HEAD * h, HEAD * (h + 1))
            qh, kh, vh = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            D = jax.vmap(lambda kp: P.decay_matrix(kp, T))(kappa[:, h])
            A = (qh @ kh.transpose(0, 2, 1)) * D
            outs.append(A @ vh)
        ret = jnp.concatenate(outs, axis=-1)
        ret = nn.GroupNorm(num_groups=NHEAD)(ret.reshape(-1, HEAD)).reshape(b, T, EMBED)
        return (jax.nn.swish(k) * ret) @ wo


class ModelK(nn.Module):
    use_type: bool
    per_type: bool
    n_types: int

    @nn.compact
    def __call__(self, feat, type_id):
        h = nn.Dense(EMBED)(feat)
        if self.use_type:
            emb = nn.Embed(self.n_types, EMBED)(type_id)
            h = h + emb[:, None, :]
        h = MSRetentionK(per_type=self.per_type, n_types=self.n_types)(h, type_id)
        return nn.Dense(1)(h)[..., 0]


def build_trainer(use_type, per_type, n_types, append_type):
    model = ModelK(use_type=use_type, per_type=per_type, n_types=n_types)

    def single(key, alphas_arr, type_noise):
        ik, sk, ek = jax.random.split(key, 3)
        feat0, tid0, _ = make_batch(ik, B, alphas_arr, n_types, append_type, type_noise)
        params = model.init(ik, feat0, tid0)
        opt = optax.chain(optax.zero_nans(), optax.clip_by_global_norm(1.0),
                          optax.adam(3e-3))
        opt_state = opt.init(params)

        def body(carry, _):
            params, opt_state, rng = carry
            rng, kb = jax.random.split(rng)
            feat, tid, y = make_batch(kb, B, alphas_arr, n_types, append_type, type_noise)

            def loss_fn(p):
                pred = model.apply(p, feat, tid)
                return jnp.mean((pred[:, WARMUP:] - y[:, WARMUP:]) ** 2)

            l, g = jax.value_and_grad(loss_fn)(params)
            upd, opt_state = opt.update(g, opt_state)
            return (optax.apply_updates(params, upd), opt_state, rng), l

        (params, _, _), _ = jax.lax.scan(body, (params, opt_state, sk), None, length=STEPS)

        fe, te, ye = make_batch(ek, 4000, alphas_arr, n_types, append_type, type_noise)
        pred = model.apply(params, fe, te)
        err = (pred[:, WARMUP:] - ye[:, WARMUP:]) ** 2
        rowmask = lambda kk: (te == kk).astype(jnp.float32)
        per = jnp.stack([(rowmask(kk)[:, None] * err).sum() / (rowmask(kk).sum() * err.shape[1])
                         for kk in range(n_types)])
        if per_type:
            w = params["params"]["MSRetentionK_0"]["decay_logits"]
            kappa_hk = P.base_kappa()[:, None] * jax.nn.sigmoid(w)   # (NHEAD, K)
        else:
            kappa_hk = jnp.broadcast_to(P.base_kappa()[:, None], (NHEAD, n_types))
        return jnp.mean(err), per, kappa_hk

    return jax.jit(jax.vmap(single, in_axes=(0, None, None)))


METHODS = [("sable_pad", False, False), ("hetsable_film", True, False),
           ("hetsable_decay", False, True), ("hetsable_full", True, True)]


def main():
    nseeds = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    keys = jax.random.split(jax.random.PRNGKey(0), nseeds)
    rows, krows = [], []

    def run(exp, alphas, n_types, append_type, type_noise):
        short = n_types - 1
        aarr = jnp.asarray(alphas, dtype=jnp.float32)
        for name, ut, pt in METHODS:
            trainer = build_trainer(ut, pt, n_types, append_type)
            total, per, kap = trainer(keys, aarr, float(type_noise))
            total = np.asarray(total); per = np.asarray(per); kap = np.asarray(kap)
            for s in range(nseeds):
                rows.append(dict(experiment=exp, method=name, seed=s,
                                 alphaB=float(alphas[short]), n_types=n_types,
                                 append_type=int(append_type), type_noise=float(type_noise),
                                 total=float(total[s]), short=float(per[s, short]),
                                 long=float(per[s, 0])))
                for h in range(NHEAD):
                    for kk in range(n_types):
                        krows.append(dict(experiment=exp, method=name, seed=s, head=h,
                                          type=kk, alpha_target=float(alphas[kk]),
                                          kappa=float(kap[s, h, kk])))
            print(f"[{exp}] {name:15s} short={per[:,short].mean():.4f}+-{per[:,short].std():.4f} "
                  f"total={total.mean():.4f}", flush=True)

    for aB in [0.95, 0.80, 0.60, 0.40, 0.20]:
        run(f"divergence_aB{aB}", [0.95, aB], 2, False, 0.0)
    for noise in [0.0, 0.5]:
        run(f"recover_noise{noise}", [0.95, 0.40], 2, True, noise)

    with open("tcm_results2.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open("learned_kappa.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(krows[0].keys()))
        w.writeheader(); w.writerows(krows)
    print(f"\nwrote tcm_results2.csv ({len(rows)} rows), learned_kappa.csv ({len(krows)} rows)")


if __name__ == "__main__":
    main()
