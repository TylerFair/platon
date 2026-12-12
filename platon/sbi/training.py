"""One-planet simulations and conditional density training."""
import json

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import optax

from .flow import NPE


def observations(target):
    timing = target.full._get("time_shifts")
    return np.concatenate([np.asarray(x, float) for x in
                           (target.data[1], timing, target.data[4]) if x is not None])


def simulate(target, rng, n, proposal=None):
    """Spend exactly n trials. Invalid atmospheres never become training rows.

    Restore integrated coordinates with independent prior draws. Sampled
    nuisance coordinates stay tied to their original row, including shared
    names. The scalar likelihood builds the same means and variances for
    transit, timing and eclipse as it uses for inference.
    """
    if proposal is None:
        u = rng.random((n, target.dim))
        valid = np.ones(n, bool)
    else:
        u, q, _ = proposal.draw(rng, n)
        valid = np.isfinite(q)
    full = target.full
    cube = rng.random((n, len(full.fit_param_names)))
    for i, name in enumerate(target.names):
        cube[:, full.fit_param_names.index(name)] = u[:, i]
    obs = observations(target)
    features = np.empty((n, len(obs)))
    for i, row in enumerate(full._from_unit_interval_batch(cube)):
        if not valid[i]:
            continue
        blocks = target.scalar(row, fit_info=full, _return_blocks=True)
        if np.isscalar(blocks):
            valid[i] = False
            continue
        residual, variance = map(np.concatenate, zip(*blocks.values()))
        features[i] = obs + residual + rng.normal(size=len(obs))*np.sqrt(variance)
        valid[i] = np.isfinite(features[i]).all()
    return u[valid], features[valid]


@eqx.filter_jit
def _update(model, state, optimizer, u, f):
    def loss(m):
        return -jnp.mean(m.log_prob(u, f))

    value, grads = eqx.filter_value_and_grad(loss)(model)
    grads = eqx.tree_at(lambda m: (m.fmean, m.fstd), grads,
                        (jnp.zeros_like(model.fmean), jnp.zeros_like(model.fstd)))
    updates, state = optimizer.update(grads, state)
    return eqx.apply_updates(model, updates), state, value


def train(u, features, rng, *, steps, batch=128, lr=.001, model=None,
          architecture=None, checkpoint=None):
    """Fit a proposal only. Later simulations need no posterior interpretation."""
    if steps < 1 or batch < 1 or len(u) < 2 or len(u) != len(features):
        raise ValueError("Training requires positive steps, batch and at least two valid rows")
    architecture = dict(architecture or {})
    spec = dict(nfeat=features.shape[1], dim=u.shape[1], **architecture)
    if model is None:
        key = jax.random.PRNGKey(int(rng.integers(2**31)))
        model = NPE(key, fmean=features.mean(0), fstd=np.maximum(features.std(0), 1e-12), **spec)
    optimizer = optax.chain(optax.clip_by_global_norm(5.), optax.adam(lr))
    state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    for _ in range(steps):
        idx = rng.integers(len(u), size=batch)
        model, state, loss = _update(model, state, optimizer, jnp.asarray(u[idx], jnp.float32),
                                     jnp.asarray(features[idx], jnp.float32))
    if not np.isfinite(float(loss)) or not all(np.isfinite(np.asarray(x)).all()
                                               for x in jax.tree_util.tree_leaves(model)
                                               if eqx.is_array(x)):
        raise FloatingPointError("Nonfinite flow training")
    if checkpoint is not None:
        with open(checkpoint, "wb") as f:
            f.write((json.dumps(dict(spec=spec, steps=steps))+"\n").encode())
            eqx.tree_serialise_leaves(f, model)
    return model, float(loss)


def load(path):
    """Restore the final update without Python object deserialization."""
    with open(path, "rb") as f:
        header = json.loads(f.readline())
        spec = header["spec"]
        template = NPE(jax.random.PRNGKey(0), fmean=np.zeros(spec["nfeat"]),
                       fstd=np.ones(spec["nfeat"]), **spec)
        return eqx.tree_deserialise_leaves(f, template)
