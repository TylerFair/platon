"""Opt-in transit dispatch. Only the JAX forward call is batched."""
from collections import Counter, defaultdict

import numpy as np

from ._batched_forward_model import mapped_depths
from .transit_depth_calculator import unpack_depths


class BatchedLikelihood:
    """Map eligible limbs and retain scalar preparation, scoring and rejection."""

    def __init__(self, scalar, calc, fit, transit_only, batch_size):
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        self.scalar, self.calc, self.fit = scalar, calc, fit
        self.batch_size = batch_size
        self.counts = Counter()
        self.last_reasons = []
        self.fallback = None
        defaults = {k: p.best_guess for k, p in fit.all_params.items()}
        if not transit_only:
            self.fallback = "non_transit"
        elif defaults.get("n") is not None or "n" in fit.fit_param_names:
            self.fallback = "mie"
        elif defaults.get("transit_visits"):
            self.fallback = "visits"
        elif defaults.get("fit_clr"):
            self.fallback = "clr"
        self.fraction = (fit.fit_param_names.index("sector1.fraction")
                         if "sector1.fraction" in fit.fit_param_names else None)

    def __call__(self, rows):
        return self._run(rows, np.full(len(rows), -np.inf), False)

    def blocks(self, rows):
        """Residual blocks of each row as the scalar _return_blocks gives them.

        Rejected rows give -inf. Used to simulate, never to score.
        """
        out = np.empty(len(rows), dtype=object)
        out[:] = -np.inf
        return self._run(rows, out, True)

    def _run(self, rows, scores, blocks):
        rows = np.asarray(rows)
        if rows.ndim != 2 or rows.shape[1] != len(self.fit.fit_param_names):
            raise ValueError("Expected (n_points, n_params) likelihood input")
        self.last_reasons = np.full(len(rows), "rejected", dtype=object)
        for i in range(0, len(rows), self.batch_size):
            sl = slice(i, i+self.batch_size)
            self._chunk(rows[sl], scores[sl], self.last_reasons[sl], blocks)
        self.counts.update(self.last_reasons)
        return scores

    @property
    def n_fallback(self):
        return sum(n for key, n in self.counts.items() if key.startswith("scalar_"))

    def _chunk(self, rows, scores, reasons, blocks=False):
        groups = defaultdict(list)
        pending = {}
        for i, row in enumerate(rows):
            reason = self.fallback
            if self.fraction is not None and row[self.fraction] in (0., 1.):
                reason = "endpoint"
            if reason:
                reasons[i] = "scalar_" + reason
                scores[i] = self.scalar(row, _return_blocks=blocks)
                continue
            request = self.scalar(row, _prepare_only=True)
            if np.isscalar(request):
                # Invalid prior, chemistry or profile. A programming error
                # must propagate, never be interpreted as a rejected row.
                if request != -np.inf:
                    raise RuntimeError("Unexpected scalar during transit preparation")
                continue
            lanes, finish = request
            pending[i] = ([None]*len(lanes), finish)
            for j, (cfg, inputs, fraction) in enumerate(lanes):
                groups[cfg, 0 < fraction < 1].append((i, j, inputs, fraction))

        for (cfg, dual), lanes in groups.items():
            results = mapped_depths(cfg, self.calc.atm.device_data(),
                                    [lane[2] for lane in lanes], dual=dual,
                                    batch_size=self.batch_size)
            for (i, j, _, fraction), packed in zip(lanes, results, strict=True):
                depths, unbound = unpack_depths(packed, fraction)
                if not unbound:
                    pending[i][0][j] = depths

        for i, (depths, finish) in pending.items():
            if all(d is not None for d in depths):
                scores[i] = finish(depths, return_blocks=blocks)
                reasons[i] = "mapped"
