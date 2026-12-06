"""Type-Conditioned Memory (TCM) probe: does per-type retention decay (HetSable 3.2)
provide a capability that shared-decay retention (Sable-Pad / HetSable-FiLM) lacks?

Task -- dual-timescale EMA tracking. Each agent receives an iid scalar stream x_t and
must output, at every step, the exponential moving average of its own stream at a
*type-specific* time constant:
    type A ("integrator"): long  EMA, alpha_A = 0.95  (timescale ~20 steps)
    type B ("reactor"):    short EMA, alpha_B = 0.40  (timescale ~1.3 steps)
This is exactly what a retention head computes (a kappa-weighted running sum), so the
optimal decay differs by type. Crucially the base multi-scale decays of Sable span only
LONG timescales (1/32..1/512); per-type decay can only *shorten* (sigmoid<1), so the
short-memory type B is reachable by per-type decay but NOT by the shared long heads.

We compare three models, identical except for the memory/IO conditioning:
  sable_pad      : no type info,           shared decay   (type-blind baseline)
  hetsable_film  : type embedding in IO,   shared decay   (3.1 only)
  hetsable_full  : type embedding in IO,   per-type decay (3.1 + 3.2)
The scientific question is whether hetsable_full beats hetsable_film -- i.e. whether the
DECAY conditioning (3.2), not just the IO conditioning, adds anything.

Faithful reimplementation of MultiScaleRetention with the exact Sable base-kappa init
(het_sable_network.py:583) and the exact per-type rule kappa_{h,k}=kappa_h*sigmoid(w).
"""
import sys

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import linen as nn

EMBED, NHEAD, T = 64, 4, 64
HEAD = EMBED // NHEAD
ALPHA = {0: 0.95, 1: 0.40}          # long / short target EMA time constants
N_TYPES = 2
WARMUP = 8                          # ignore first steps in the loss (EMA transient)
DECAY_SCALING = 1.0                 # base kappa spans full long range (no compression)


def base_kappa():
    bk = 1 - jnp.exp(jnp.linspace(jnp.log(1 / 32), jnp.log(1 / 512), NHEAD))
    return bk * DECAY_SCALING       # (NHEAD,), ~0.969..0.998 -> long timescales only


def decay_matrix(kappa, t):
    n = jnp.arange(t)[:, None]
    m = jnp.arange(t)[None, :]
    d = kappa ** jnp.maximum(n - m, 0)  # clamp: kappa**(negative) overflows -> 0*inf = NaN grads
    return jnp.where(n >= m, d, 0.0)  # (T,T) causal kappa^(i-j)


class MSRetention(nn.Module):
    """Multi-scale retention block; per_type=True learns kappa_{h,k}=kappa_h*sigmoid(w)."""
    per_type: bool

    @nn.compact
    def __call__(self, x, type_id):  # x: (B,T,E), type_id: (B,) in {0..K-1}
        B = x.shape[0]
        wq = self.param("wq", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wk = self.param("wk", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wv = self.param("wv", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        wo = self.param("wo", nn.initializers.xavier_uniform(), (EMBED, EMBED))
        q, k, v = x @ wq, x @ wk, x @ wv
        bk = base_kappa()
        if self.per_type:
            # kappa_{h,k} = kappa_h * sigmoid(w_{h,k}); init sigmoid~0.95 (logit 3.0)
            w = self.param("decay_logits", lambda _, s: jnp.full(s, 3.0), (NHEAD, N_TYPES))
            kappa_hk = bk[:, None] * jax.nn.sigmoid(w)         # (NHEAD, N_TYPES)
            kappa = kappa_hk[:, type_id].T                     # (B, NHEAD)
        else:
            kappa = jnp.broadcast_to(bk, (B, NHEAD))           # shared across types
        outs = []
        for h in range(NHEAD):
            sl = slice(HEAD * h, HEAD * (h + 1))
            qh, kh, vh = q[:, :, sl], k[:, :, sl], v[:, :, sl]
            D = jax.vmap(lambda kp: decay_matrix(kp, T))(kappa[:, h])   # (B,T,T)
            A = (qh @ kh.transpose(0, 2, 1)) * D                        # (B,T,T)
            outs.append(A @ vh)                                        # (B,T,HEAD)
        ret = jnp.concatenate(outs, axis=-1)                           # (B,T,E)
        ret = nn.GroupNorm(num_groups=NHEAD)(ret.reshape(-1, HEAD)).reshape(B, T, EMBED)
        return (jax.nn.swish(k) * ret) @ wo


class Model(nn.Module):
    use_type: bool
    per_type: bool

    @nn.compact
    def __call__(self, x_scalar, type_id):   # x_scalar: (B,T)
        h = nn.Dense(EMBED)(x_scalar[..., None])
        if self.use_type:
            emb = nn.Embed(N_TYPES, EMBED)(type_id)            # (B,E)
            h = h + emb[:, None, :]
        h = MSRetention(per_type=self.per_type)(h, type_id)
        return nn.Dense(1)(h)[..., 0]                          # (B,T)


def make_batch(key, B):
    kx, kt = jax.random.split(key)
    x = jax.random.normal(kx, (B, T))
    type_id = jax.random.randint(kt, (B,), 0, N_TYPES)
    # per-sample target EMA at its type's alpha
    def ema(alpha, xs):
        def step(c, xt):
            c = alpha * c + (1 - alpha) * xt
            return c, c
        _, ys = jax.lax.scan(step, 0.0, xs)
        return ys
    alphas = jnp.where(type_id == 0, ALPHA[0], ALPHA[1])
    y = jax.vmap(ema)(alphas, x)                              # (B,T)
    return x, type_id, y


def train(name, use_type, per_type, steps=2500, B=256, seed=0):
    key = jax.random.PRNGKey(seed)
    model = Model(use_type=use_type, per_type=per_type)
    x, tid, y = make_batch(key, B)
    params = model.init(key, x, tid)
    opt = optax.adam(3e-3)
    opt_state = opt.init(params)

    def loss_fn(p, x, tid, y):
        pred = model.apply(p, x, tid)
        return jnp.mean((pred[:, WARMUP:] - y[:, WARMUP:]) ** 2)

    @jax.jit
    def step_fn(p, os, x, tid, y):
        l, g = jax.value_and_grad(loss_fn)(p, x, tid, y)
        upd, os = opt.update(g, os)
        return optax.apply_updates(p, upd), os, l

    k = key
    for s in range(steps):
        k, kb = jax.random.split(k)
        x, tid, y = make_batch(kb, B)
        params, opt_state, l = step_fn(params, opt_state, x, tid, y)

    # eval on fresh large batch, per-type MSE
    xe, te, ye = make_batch(jax.random.PRNGKey(999), 4000)
    pred = model.apply(params, xe, te)
    err = (pred[:, WARMUP:] - ye[:, WARMUP:]) ** 2
    mse_A = float(jnp.mean(err[te == 0]))
    mse_B = float(jnp.mean(err[te == 1]))
    mse = float(jnp.mean(err))
    print(f"{name:16s} | MSE total {mse:.4f} | typeA(long) {mse_A:.4f} | typeB(short) {mse_B:.4f}")
    return mse, mse_A, mse_B


if __name__ == "__main__":
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    print(f"=== TCM probe (seed {seed}) base-kappa range "
          f"{float(base_kappa().min()):.3f}..{float(base_kappa().max()):.3f} ===")
    train("sable_pad", use_type=False, per_type=False, seed=seed)
    train("hetsable_film", use_type=True, per_type=False, seed=seed)
    train("hetsable_full", use_type=True, per_type=True, seed=seed)
