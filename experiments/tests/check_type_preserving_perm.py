"""Unit test for mava.utils.heterogeneity.type_preserving_permutation."""

import collections
import itertools

import jax
import jax.numpy as jnp
import numpy as np

from mava.utils.heterogeneity import type_preserving_permutation

cases = {
    "hetero_lbf [0,0,1,1]": [0, 0, 1, 1],
    "interleaved [1,0,1,0,2]": [1, 0, 1, 0, 2],
    "3s5z": [0] * 3 + [1] * 5,
    "single type": [0] * 4,
}
fn = jax.jit(type_preserving_permutation)
for name, t in cases.items():
    types = jnp.asarray(t, jnp.int32)
    keys = jax.random.split(jax.random.PRNGKey(0), 20000)
    perms = np.asarray(jax.vmap(fn, in_axes=(0, None))(keys, types))
    tn = np.asarray(t)
    assert all(sorted(p) == list(range(len(t))) for p in perms[:500]), "not a permutation"
    assert np.all(tn[perms] == tn[None]), "type not preserved"
    # Every within-type permutation should appear, roughly uniformly.
    expected = 1
    for c in collections.Counter(t).values():
        expected *= len(list(itertools.permutations(range(c))))
    counts = collections.Counter(map(tuple, perms))
    freq = np.array(list(counts.values())) / len(perms)
    print(f"{name:<26} types preserved: OK | distinct perms {len(counts)}/{expected} | "
          f"freq min/max {freq.min():.4f}/{freq.max():.4f} (uniform {1/expected:.4f})")
    assert len(counts) == expected
print("type_preserving_permutation: all checks passed")
