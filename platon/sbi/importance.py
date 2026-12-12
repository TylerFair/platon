"""Fixed-size, independent importance streams. Never smooth the weights."""
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.special import logsumexp

from ..psis import psislw


@dataclass(frozen=True)
class Criteria:
    min_ess: float = 1000
    max_k: float = .7
    logz_tol: float = .15
    mass_tol: float = .05
    cdf_tol: float = .08

    def __post_init__(self):
        if not all(np.isfinite(v) for v in vars(self).values()) or self.min_ess <= 0 or min(
                self.logz_tol, self.mass_tol, self.cdf_tol) < 0:
            raise ValueError("Invalid IS diagnostics thresholds")


def _stream(target, proposal, seed, n, regions, criteria):
    u, logq, hist = proposal.draw(np.random.default_rng(seed), n)
    # +inf marks a rejected Gaussian trial. Keep it in the denominator.
    active = logq != np.inf
    logl = np.full(n, -np.inf)
    if active.any():
        logl[active] = target(u[active])
    lw = logl - logq
    if np.any(np.isnan(lw) | np.isposinf(lw)):
        raise FloatingPointError("Invalid importance weights")
    total = logsumexp(lw)
    w = np.zeros(n)
    ess, k = 0., np.inf
    if np.isfinite(total):
        w = np.exp(lw-total)
        ess = 1 / (w @ w)
        if np.all(lw == lw[0]):
            k = -np.inf  # exactly constant weights
        else:
            _, k = psislw(lw.copy())
    physical = target.physical(u)
    masses = {}
    for name, region in regions.items():
        mask = np.asarray(region(physical))
        if mask.shape != (n,) or mask.dtype != bool:
            raise ValueError("Regions must return one boolean per physical sample")
        masses[name] = w[mask].sum() if ess else np.nan
    diagnostics = dict(seed=seed, n=n, evaluated=int(active.sum()), finite=int((lw > -np.inf).sum()),
                       logz=total-np.log(n), ess=ess, pareto_k=k, max_weight=w.max(),
                       regional_mass=masses, passed=bool(ess >= criteria.min_ess and k <= criteria.max_k))
    return dict(diagnostics=diagnostics, cube=u, samples=physical, logq=logq, logl=logl,
                logw=lw, weights=w, histogram=hist)


def _distance(a, b):
    # Evaluate both empirical CDFs at the end of each tie.
    w = np.r_[a["weights"], -b["weights"]]
    distance = 0.
    for x in np.vstack([a["samples"], b["samples"]]).T:
        order = x.argsort()
        last = np.r_[np.diff(x[order]) != 0, True]
        distance = max(distance, np.abs(w[order].cumsum()[last]).max())
    return distance


def estimate(target, proposal, *, seed, n, replicates=2, regions=None, criteria=Criteria()):
    """Region callables receive rows in reduced physical FitInfo order."""
    if replicates < 2 or n < 32:
        raise ValueError("Use at least two independent streams of at least 32 draws")
    seeds = np.random.SeedSequence(seed).spawn(replicates)
    streams = []
    for child in seeds:
        stream_seed = int(child.generate_state(1, dtype=np.uint64)[0])
        try:
            stream = _stream(target, proposal, stream_seed, n, regions or {}, criteria)
        except FloatingPointError as exc:
            # Keep the other independent streams even on a numerical failure.
            stream = dict(diagnostics=dict(seed=stream_seed, n=n, passed=False, error=str(exc)))
        streams.append(stream)
    if any("error" in s["diagnostics"] for s in streams):
        return dict(passed=False, criteria=criteria, streams=streams, comparisons=[], pooled=None)
    pairs = []
    for i, j in combinations(range(replicates), 2):
        a, b = streams[i], streams[j]
        x, y = a["diagnostics"], b["diagnostics"]
        valid = bool(x["ess"] and y["ess"])
        dz = abs(x["logz"]-y["logz"]) if valid else np.inf
        dm = max((abs(m-y["regional_mass"][k]) for k, m in x["regional_mass"].items()),
                 default=0.) if valid else np.inf
        ks = _distance(a, b) if valid else np.inf
        pairs.append(dict(pair=(i, j), logz_delta=dz, max_mass_delta=dm, max_cdf_delta=ks,
                          agree=bool(dz <= criteria.logz_tol and dm <= criteria.mass_tol
                                     and ks <= criteria.cdf_tol)))
    passed = all(s["diagnostics"]["passed"] for s in streams) and all(p["agree"] for p in pairs)
    pooled = None
    if passed:
        pooled = {key: np.concatenate([s[key] for s in streams])
                  for key in ("samples", "logl", "logw")}
        total = logsumexp(pooled["logw"])
        pooled.update(weights=np.exp(pooled["logw"]-total), logz=total-np.log(n*replicates))
    return dict(passed=passed, criteria=criteria, streams=streams, comparisons=pairs, pooled=pooled)
