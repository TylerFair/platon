"""Bounded batches of the scalar JAX transit kernels."""
from functools import partial

import jax
import numpy as np

from . import _forward_model as fm


@partial(jax.jit, static_argnums=(0, 3))
def _mapped(cfg, data, inputs, dual):
    # Use scalar-shaped opacity/tau intermediates, preserving the reduction
    # order of each limb. ForwardInputs is a pytree including optional VMRs.
    kernel = fm._transit_depths_dual if dual else fm._transit_depths_only
    return jax.lax.map(lambda lane: kernel(cfg, data, lane), inputs)


def mapped_depths(cfg, data, inputs, *, dual=False, batch_size=32):
    """Yield packed outputs in order. Pad only the final short device call."""
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    for start in range(0, len(inputs), batch_size):
        chunk = inputs[start:start+batch_size]
        padded = list(chunk) + [chunk[-1]] * (batch_size-len(chunk))
        rows = jax.tree_util.tree_map(lambda *xs: np.stack(xs), *padded)
        result = np.asarray(_mapped(cfg, data, rows, dual))
        yield from result[:len(chunk)]
