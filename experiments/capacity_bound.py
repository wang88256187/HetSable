"""Numerical check of the capacity-separation result for shared vs. per-type decays.

K types must track EMAs with distinct constants alpha_k. A retention predictor with H decays
kappa_1..kappa_H shared by all types (fixed OR learned), and arbitrary type-conditioned
q/k/v/output maps, has per-type error at least

    bound_k(kappa) = min_c  mean_{p in [warm, T)} sum_{d=1..p} ((1-alpha_k) alpha_k^d - sum_h c_h kappa_h^d)^2

(Prop. 1 applied to type k; the coefficients c may depend on the type, the decays may not).
The best a shared bank can do is eps*(H) = min_kappa sum_k bound_k(kappa), i.e. the error of a
perfectly trained shared learnable decay. Per-type decay sets kappa_{1,k} = alpha_k and reaches
0 with a single head. This script computes eps*(H) for H = 1..K by multi-start optimisation.
"""
import itertools

import numpy as np
from scipy.optimize import minimize

T, WARM = 64, 8
ALPHAS = np.array([0.95, 0.70, 0.40, 0.15])  # the 4-type capacity probe / TypedRecall-like setting


def lag_rows(warm=WARM, t=T):
    """Stacked lag profiles over evaluated positions, so one c serves all positions."""
    return [np.arange(1, p + 1) for p in range(warm, t)]


ROWS = lag_rows()
D = np.concatenate(ROWS).astype(float)  # all lags, stacked over positions
NPOS = len(ROWS)


def bound_k(alpha, kappas):
    target = (1 - alpha) * alpha ** D
    basis = np.stack([k ** D for k in kappas], axis=1)
    c, *_ = np.linalg.lstsq(basis, target, rcond=None)
    r = target - basis @ c
    return float(r @ r) / NPOS


def total(kappas, alphas=ALPHAS):
    return sum(bound_k(a, kappas) for a in alphas)


def eckart_young(h, alphas=ALPHAS):
    """Closed-form lower bound on eps*(H) (appendix, Prop. 2(a)): for each number of past inputs
    L, no H-dimensional subspace -- exponential or not -- gets closer to the G target profiles
    than the sum of the G-H smallest squared singular values of U_L = [u_1 .. u_G]."""
    total_ = 0.0
    for lags in ROWS:
        u = np.stack([(1 - a) * a ** lags.astype(float) for a in alphas], axis=1)  # (L, G)
        sv = np.linalg.svd(u, compute_uv=False)
        total_ += float(np.sum(sv[h:] ** 2))
    return total_ / NPOS


def eps_star(h, alphas=ALPHAS, starts=60, seed=0):
    rng = np.random.default_rng(seed)
    logit = lambda k: np.log(k) - np.log1p(-k)
    sig = lambda z: 1 / (1 + np.exp(-z))
    best = (np.inf, None)
    inits = [np.array(c) for c in itertools.combinations(alphas, h)]   # put heads on targets
    inits += [rng.uniform(0.05, 0.99, h) for _ in range(starts)]
    for k0 in inits:
        res = minimize(lambda z: total(sig(z), alphas), logit(np.clip(k0, 1e-3, 1 - 1e-3)),
                       method="Nelder-Mead", options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-14})
        if res.fun < best[0]:
            best = (res.fun, np.sort(sig(res.x)))
    return best


if __name__ == "__main__":
    print(f"alphas = {ALPHAS.tolist()}, positions [{WARM},{T})")
    per_type = [bound_k(a, [a]) for a in ALPHAS]
    print(f"per-type decay, H=1 (kappa_k = alpha_k): total bound = {sum(per_type):.2e}")
    for h in range(1, len(ALPHAS) + 1):
        val, k = eps_star(h)
        uncovered = [a for a in ALPHAS if np.min(np.abs(k - a)) > 1e-3]
        print(f"shared decay, H={h}: eps* = {val:.4e} at kappa = {np.round(k, 3).tolist()} "
              f"(types not matched by a head: {uncovered}); "
              f"Eckart-Young lower bound = {eckart_young(h):.4e}")
