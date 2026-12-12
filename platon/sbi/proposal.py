"""A fixed, evaluable mixture in the learned cube for independent validation.

The histogram is estimated before the evaluation stream begins. The Gaussian
and inflated Gaussian live in probit coordinates of the flow base. All spline
operations and network weights for density evaluation and draws use float64.
No EPS interior clipping, smoothing, weight-dependent retries or ESS stopping.
"""
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import enable_x64
from scipy.special import ndtr, ndtri

from .nsf import rqs

# A Gaussian pushed through Phi can round to exactly one. Use a sub-density
# on a fixed box in y and assign the missing probability to a cemetery atom
# of zero target mass. The histogram still covers the *whole* open cube.
# Never condition on acceptance. The rejected trials count towards N.
Y_LIMIT = 6.0


@eqx.filter_jit
def _transform(flow, context, points, inverse):
    def one(x):
        logdet = 0.
        for layer in (reversed(flow.layers) if inverse else flow.layers):
            idx = np.asarray(layer.trans, dtype=int)
            y, ld = rqs(x[idx], *layer.params(x, context), inverse=inverse, eps=0.)
            logdet = logdet + jnp.sum(ld)  # forward logdet for either direction
            x = x.at[idx].set(y)
        return x, logdet
    return jax.vmap(one)(points)


class FrozenProposal:
    """The p2/F1 proposal with the previously estimated marginals held fixed."""

    def __init__(self, model, obs, m, cov, hist, alpha=.1, tail_w=.2, tail_infl=1.5,
                 batch=8192):
        self.mean = np.array(m, dtype=float, copy=True)
        self.d = self.mean.size
        self.L = np.linalg.cholesky(cov)
        self.Li = np.linalg.inv(self.L)
        self.hist = np.array(hist, dtype=float, copy=True)
        if self.hist.shape[0] != self.d or self.hist.ndim != 2 or not np.all(self.hist > 0):
            raise ValueError('Need positive marginal histogram probabilities for every dimension')
        self.hist /= self.hist.sum(1, keepdims=True)
        self.cdf = self.hist.cumsum(1)
        self.cdf[:, -1] = 1.
        self.bins = self.hist.shape[1]
        self.alpha, self.tail_w, self.scale = float(alpha), float(tail_w), float(tail_infl)
        if not (0 < self.alpha < 1 and 0 < self.tail_w < 1 and self.scale >= 1):
            raise ValueError('Invalid mixture parameters')
        self.batch = batch
        with enable_x64():
            self.context = model.context(jnp.asarray(obs, jnp.float32)[None])[0].astype(jnp.float64)
            self.flow = jax.tree_util.tree_map(
                lambda x: x.astype(jnp.float64) if eqx.is_inexact_array(x) else x, model.flow)

    def transform(self, points, inverse):
        chunks, lds = [], []
        with enable_x64():
            for start in range(0, len(points), self.batch):
                pts = points[start:start+self.batch]
                n = len(pts)
                pts = np.pad(pts, ((0, self.batch - n), (0, 0)), mode='edge')
                v, ld = _transform(self.flow, self.context, jnp.asarray(pts, jnp.float64), inverse)
                chunks.append(np.asarray(v)[:n])
                lds.append(np.asarray(ld)[:n])
        return np.concatenate(chunks), np.concatenate(lds)

    def _density(self, u, y, ld):
        """log[(1-alpha) q_flow(u) g(y)/phi(y) + alpha h(u)]."""
        idx = np.minimum((self.bins * u).astype(int), self.bins - 1)
        lh = np.log(self.hist[np.arange(self.d), idx] * self.bins).sum(1)
        r2 = np.sum(((y - self.mean) @ self.Li.T)**2, axis=1)
        log_base_ratio = (np.log(np.diag(self.Li)).sum() + .5 * np.sum(y**2, axis=1)
                          + np.logaddexp(np.log1p(-self.tail_w) - .5 * r2,
                                         np.log(self.tail_w) - self.d * np.log(self.scale)
                                         - .5 * r2 / self.scale**2))
        in_box = np.all(np.abs(y) < Y_LIMIT, axis=1)
        lg = np.where(in_box, ld + log_base_ratio, -np.inf)
        return np.logaddexp(np.log1p(-self.alpha) + lg, np.log(self.alpha) + lh)

    @staticmethod
    def probit(v):
        # At a transformed endpoint q_G = 0. A finite sentinel avoids inf-inf.
        if not np.all((v >= 0) & (v <= 1)):
            raise FloatingPointError('Flow output outside the cube')
        return ndtri(np.clip(v, ndtr(-Y_LIMIT-1), ndtr(Y_LIMIT+1)))

    def log_prob(self, u):
        v, ld = self.transform(u, False)
        return self._density(u, self.probit(v), ld)

    def draw(self, rng, n):
        # The shuffled component labels are independent Bernoulli trials.
        # Avoid dependence on the numbers in other components in stream tests.
        is_hist = rng.random(n) < self.alpha
        nh, ng = int(is_hist.sum()), int((~is_hist).sum())
        u, y, ld = np.empty((n, self.d)), np.empty((n, self.d)), np.empty(n)
        rejected = np.zeros(n, dtype=bool)
        if ng:
            z = rng.standard_normal((ng, self.d))
            z[rng.random(ng) < self.tail_w] *= self.scale
            yg = self.mean + z @ self.L.T
            outside = np.any(np.abs(yg) >= Y_LIMIT, axis=1)
            rejected[~is_hist] = outside
            yg[outside] = 0.  # padding, always assigned zero weight
            base = ndtr(yg)
            u[~is_hist], ld[~is_hist] = self.transform(base, True)
            y[~is_hist] = yg
        if nh:
            for j in range(self.d):
                b = np.searchsorted(self.cdf[j], rng.random(nh), side="right")
                u[is_hist, j] = (b + rng.random(nh)) / self.bins
            base, ld[is_hist] = self.transform(u[is_hist], False)
            y[is_hist] = self.probit(base)
        if not np.all((u > 0) & (u < 1) & np.isfinite(y)) or not np.isfinite(ld).all():
            raise FloatingPointError('Invalid proposal draw')
        logq = self._density(u, y, ld)
        logq[rejected] = np.inf  # callers must retain these -inf log weights
        return u, logq, is_hist



def freeze(model, obs, rng, n, bins=32):
    """Estimate the defensive marginals from a separate flow sample."""
    d = model.flow.dim
    args = (model, obs, np.zeros(d), np.eye(d))
    batch = min(n, 2048)
    base = FrozenProposal(*args, np.ones((d, bins)), batch=batch)
    u, _ = base.transform(rng.random((n, d)), True)
    hist = np.array([np.histogram(x, bins=bins, range=(0., 1.))[0] for x in u.T])
    return FrozenProposal(*args, hist + 1., batch=batch)
