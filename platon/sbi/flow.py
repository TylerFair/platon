"""Conditional density on the prior cube."""
import equinox as eqx
import jax
import jax.numpy as jnp
from . import nsf


class NPE(eqx.Module):
    embed: eqx.nn.MLP
    flow: nsf.Flow
    fmean: jnp.ndarray
    fstd: jnp.ndarray

    def __init__(self, key, nfeat, dim, fmean, fstd, cdim=128, ewidth=512, edepth=3, layers=10, K=12,
                 width=384, focus=()):
        k1, k2 = jax.random.split(key)
        self.embed = eqx.nn.MLP(nfeat, cdim, ewidth, edepth, activation=jax.nn.gelu, key=k1)
        self.flow = nsf.Flow(k2, dim, cdim=cdim, n_layers=layers, K=K, width=width, focus=focus)
        self.fmean, self.fstd = jnp.asarray(fmean), jnp.asarray(fstd)

    def context(self, f):
        return jax.vmap(self.embed)((f - self.fmean) / self.fstd)

    def log_prob(self, u, f):
        return nsf.batch_log_prob(self.flow, u, self.context(f))
