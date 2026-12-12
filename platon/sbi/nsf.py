"""Bounded rational-quadratic neural spline flow on the unit cube [0,1]^d (Durkan et al. 2019), with
uniform base and FREE boundary derivatives, optionally conditioned on a context vector.

Direction: transform T maps data u -> base v (both in [0,1]^d); log q(u|c) = sum of log |dT/du|
(base density is 1).  Sampling inverts the layers in reverse order."""
import math

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np

EPS = 1e-6


def _knots(unnorm, min_bin):
    k = unnorm.shape[-1]
    w = jax.nn.softmax(unnorm, axis=-1)
    w = min_bin + (1 - min_bin * k) * w
    cw = jnp.concatenate([jnp.zeros(w.shape[:-1] + (1,)), jnp.cumsum(w, axis=-1)], axis=-1)
    cw = cw.at[..., -1].set(1.0)
    w = cw[..., 1:] - cw[..., :-1]
    return w, cw


def rqs(x, uw, uh, ud, inverse=False, min_bin=1e-3, min_deriv=1e-3, *, eps=EPS):
    """Elementwise bounded RQS on [0,1]; x (...), uw/uh (..., K), ud (..., K+1).  Returns (y, logdet)
    where logdet = log|dy/dx| of the forward map (x -> y) evaluated at the forward input.
    eps=0 is for float64 density evaluation and inversion on the open cube.
    Keep historical clipping for training and legacy experiments only."""
    w, cw = _knots(uw, min_bin)
    h, ch = _knots(uh, min_bin)
    d = min_deriv + jax.nn.softplus(ud)
    x = jnp.clip(x, eps, 1 - eps)
    edges = ch if inverse else cw
    idx = jnp.clip(jnp.sum(x[..., None] >= edges[..., 1:-1], axis=-1), 0, w.shape[-1] - 1)
    take = lambda a: jnp.take_along_axis(a, idx[..., None], axis=-1)[..., 0]
    xk, wk, yk, hk = take(cw[..., :-1]), take(w), take(ch[..., :-1]), take(h)
    dk, dk1 = take(d[..., :-1]), take(d[..., 1:])
    sk = hk / wk
    if not inverse:
        t = (x - xk) / wk
        t1 = t * (1 - t)
        den = sk + (dk1 + dk - 2 * sk) * t1
        y = yk + hk * (sk * t * t + dk * t1) / den
        deriv = sk ** 2 * (dk1 * t * t + 2 * sk * t1 + dk * (1 - t) ** 2) / den ** 2
        return jnp.clip(y, eps, 1 - eps), jnp.log(deriv)
    dy = x - yk
    a = hk * (sk - dk) + dy * (dk1 + dk - 2 * sk)
    b = hk * dk - dy * (dk1 + dk - 2 * sk)
    c = -sk * dy
    disc = jnp.maximum(b * b - 4 * a * c, 0.)
    t = (2 * c) / (-b - jnp.sqrt(disc))
    t = jnp.clip(t, 0., 1.)
    xo = t * wk + xk
    t1 = t * (1 - t)
    den = sk + (dk1 + dk - 2 * sk) * t1
    deriv = sk ** 2 * (dk1 * t * t + 2 * sk * t1 + dk * (1 - t) ** 2) / den ** 2
    return jnp.clip(xo, eps, 1 - eps), jnp.log(deriv)


class Coupling(eqx.Module):
    ident: tuple = eqx.field(static=True)    # indices passed through
    trans: tuple = eqx.field(static=True)    # indices transformed
    K: int = eqx.field(static=True)
    net: eqx.nn.MLP

    def __init__(self, key, ident, trans, cdim, K=12, width=256, depth=2):
        self.ident, self.trans, self.K = tuple(int(i) for i in ident), tuple(int(i) for i in trans), K
        out = len(self.trans) * (3 * K + 1)
        net = eqx.nn.MLP(len(self.ident) + cdim, out, width, depth, activation=jax.nn.gelu, key=key)
        # zero the last layer: identity at initialisation (derivative 1 needs softplus^-1(1 - min_deriv))
        last = net.layers[-1]
        net = eqx.tree_at(lambda n: n.layers[-1].weight, net, jnp.zeros_like(last.weight))
        net = eqx.tree_at(lambda n: n.layers[-1].bias, net, jnp.zeros_like(last.bias))
        self.net = net

    def params(self, u, c):
        inp = jnp.concatenate([u[np.array(self.ident, dtype=int)] * 2 - 1, c]) if c is not None else u[np.array(self.ident, dtype=int)] * 2 - 1
        p = self.net(inp).reshape(len(self.trans), 3 * self.K + 1)
        K = self.K
        return p[:, :K], p[:, K:2 * K], p[:, 2 * K:] + math.log(math.expm1(1 - 1e-3))

    def forward(self, u, c):
        uw, uh, ud = self.params(u, c)
        y, ld = rqs(u[np.array(self.trans)], uw, uh, ud)
        return u.at[np.array(self.trans)].set(y), jnp.sum(ld)

    def inverse(self, v, c):
        uw, uh, ud = self.params(v, c)    # identity part is unchanged, so params match
        x, ld = rqs(v[np.array(self.trans)], uw, uh, ud, inverse=True)
        return v.at[np.array(self.trans)].set(x), -jnp.sum(ld)


class Flow(eqx.Module):
    layers: list
    dim: int = eqx.field(static=True)

    def __init__(self, key, dim, cdim=0, n_layers=10, K=12, width=256, depth=2, focus=(), n_focus=2,
                 K_focus=24):
        rng = np.random.default_rng(0)
        keys = jax.random.split(key, n_layers + len(focus) * n_focus)
        layers = []
        for i in range(n_layers):
            perm = rng.permutation(dim)
            half = max(1, dim // 2 if i % 2 == 0 else dim - dim // 2)
            layers.append(Coupling(keys[i], np.sort(perm[half:]), np.sort(perm[:half]), cdim, K, width, depth))
        for j, f in enumerate([f for f in focus for _ in range(n_focus)]):
            rest = [i for i in range(dim) if i != f]
            layers.append(Coupling(keys[n_layers + j], rest, [f], cdim, K_focus, width, depth))
        self.layers, self.dim = layers, dim

    def log_prob(self, u, c=None):
        """u (d,), c (cdim,) or None."""
        ld = 0.
        for layer in self.layers:
            u, l = layer.forward(u, c)
            ld = ld + l
        return ld

    def sample_one(self, v, c=None):
        """base draw v (d,) in [0,1]^d -> (u, log q(u))."""
        ld = 0.
        for layer in reversed(self.layers):
            v, l = layer.inverse(v, c)
            ld = ld + l
        return v, -ld    # log q(u) = log|dT/du| = -log|dT^-1/dv|


def batch_log_prob(flow, u, c=None):
    if c is None:
        return jax.vmap(lambda a: flow.log_prob(a))(u)
    return jax.vmap(flow.log_prob)(u, c)


def batch_sample(flow, key, n, c=None):
    v = jax.random.uniform(key, (n, flow.dim), minval=EPS, maxval=1 - EPS)
    if c is None:
        return jax.vmap(lambda a: flow.sample_one(a))(v)
    cc = jnp.broadcast_to(c, (n,) + c.shape)
    return jax.vmap(flow.sample_one)(v, cc)
