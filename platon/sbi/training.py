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
    transit, timing and eclipse as it uses for inference. With batch_size,
    the forward calls are mapped and give the same blocks.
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
    rows = full._from_unit_interval_batch(cube)
    if target.simulator is not None:
        # Mapped forward calls, then the same per-row noise draws in order.
        mapped = np.full(n, -np.inf, dtype=object)
        mapped[valid] = target.simulator.blocks(rows[valid])
    for i, row in enumerate(rows):
        if not valid[i]:
            continue
        if target.simulator is not None:
            blocks = mapped[i]
        else:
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


@eqx.filter_jit
def _summed_loss(model, u, f, live):
    return -jnp.sum(jnp.where(live, model.log_prob(u, f), 0.))


def _validation_loss(model, u, f, chunk=1024):
    """Mean negative log density over every held-out row, in fixed-shape chunks."""
    total = 0.
    for start in range(0, len(u), chunk):
        n = min(chunk, len(u)-start)
        pad = ((0, chunk-n), (0, 0))
        total += float(_summed_loss(model, jnp.asarray(np.pad(u[start:start+n], pad, "edge"),
                                                       jnp.float32),
                                    jnp.asarray(np.pad(f[start:start+n], pad, "edge"),
                                                jnp.float32),
                                    jnp.arange(chunk) < n))
    return total/len(u)


def _finite(model):
    return all(np.isfinite(np.asarray(x)).all() for x in jax.tree_util.tree_leaves(model)
               if eqx.is_array(x))


def holdout(rng, n, fraction=.1):
    """Mark about ``fraction`` of n new simulations for validation only."""
    mask = np.zeros(n, bool)
    mask[rng.permutation(n)[:int(round(fraction*n))]] = True
    return mask


def train(u, features, rng, *, steps, batch=128, lr=.001, model=None, architecture=None,
          checkpoint=None, held_out=None, validation_fraction=.1, patience=20):
    """Fit a proposal only. Later simulations need no posterior interpretation.

    A held-out split (``held_out`` mask, else a random ``validation_fraction``)
    is scored once per pass over the training rows and before the first update.
    Training stops after ``patience`` passes without improvement, after
    ``steps`` updates or on a nonfinite validation loss. The model with the
    lowest validation loss is returned (the last one without validation rows).
    A fine-tuned model that only gets worse is returned unchanged. The
    checkpoint stores that model and the final update.
    """
    u, features = np.asarray(u), np.asarray(features)
    if (steps < 1 or batch < 1 or patience < 1 or len(u) < 2 or len(u) != len(features)
            or not 0 <= validation_fraction < 1):
        raise ValueError("Training requires positive steps, batch and patience and at "
                         "least two valid rows")
    if held_out is None:
        held_out = np.zeros(len(u), bool)
        n_val = int(round(validation_fraction*len(u)))
        if validation_fraction:
            held_out[rng.permutation(len(u))[:min(max(n_val, 1), len(u)-1)]] = True
    held_out = np.asarray(held_out, bool)
    if held_out.shape != (len(u),) or held_out.all():
        raise ValueError("held_out must mark some, but not all, rows")
    ut, ft, uv, fv = u[~held_out], features[~held_out], u[held_out], features[held_out]
    architecture = dict(architecture or {})
    spec = dict(nfeat=features.shape[1], dim=u.shape[1], **architecture)
    if model is None:
        key = jax.random.PRNGKey(int(rng.integers(2**31)))
        model = NPE(key, fmean=ft.mean(0), fstd=np.maximum(ft.std(0), 1e-12), **spec)
    optimizer = optax.chain(optax.clip_by_global_norm(5.), optax.adam(lr))
    state = optimizer.init(eqx.filter(model, eqx.is_inexact_array))
    every = -(-len(ut)//batch)  # one pass over the training rows
    best, best_step, best_loss, history = model, 0, np.inf, []
    if len(uv):
        history.append((0, _validation_loss(model, uv, fv)))
        best_loss = history[0][1] if np.isfinite(history[0][1]) else np.inf
    loss, step, stale = np.nan, 0, 0
    while step < steps and stale < patience:
        idx = rng.integers(len(ut), size=batch)
        model, state, loss = _update(model, state, optimizer, jnp.asarray(ut[idx], jnp.float32),
                                     jnp.asarray(ft[idx], jnp.float32))
        step += 1
        if len(uv) and (step % every == 0 or step == steps):
            value = _validation_loss(model, uv, fv)
            history.append((step, value))
            if not np.isfinite(value):
                break  # diverged. Keep the best finite model.
            if value < best_loss:
                best, best_step, best_loss, stale = model, step, value, 0
            else:
                stale += 1
    if not len(uv):
        best, best_step, best_loss = model, step, float(loss)
    if not np.isfinite(best_loss) or not _finite(best):
        raise FloatingPointError("Nonfinite flow training")
    info = dict(steps=step, best_step=best_step, stopped_early=step < steps,
                train_loss=float(loss), validation_loss=float(best_loss),
                last_finite=bool(np.isfinite(float(loss)) and _finite(model)),
                n_train=int(len(ut)), n_validation=int(len(uv)), history=history)
    if checkpoint is not None:
        header = dict(spec=spec, **{k: v for k, v in info.items() if k != "history"})
        with open(checkpoint, "wb") as f:
            f.write((json.dumps(header)+"\n").encode())
            eqx.tree_serialise_leaves(f, best)
            eqx.tree_serialise_leaves(f, model)
    return best, info


def load(path, which="best"):
    """Restore the best-validation model or the final update ("last").

    No Python object deserialization.
    """
    if which not in ("best", "last"):
        raise ValueError('which must be "best" or "last"')
    with open(path, "rb") as f:
        header = json.loads(f.readline())
        spec = header["spec"]
        template = NPE(jax.random.PRNGKey(0), fmean=np.zeros(spec["nfeat"]),
                       fstd=np.ones(spec["nfeat"]), **spec)
        model = eqx.tree_deserialise_leaves(f, template)
        if which == "last":
            model = eqx.tree_deserialise_leaves(f, template)
        return model
