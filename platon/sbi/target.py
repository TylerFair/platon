"""The prior transform absorbs the prior and Jacobian in cube coordinates."""
import numpy as np

from .. import _nuisance


class Target:
    def __init__(self, retriever, data, fit_info, *, marginalize_nuisance=False,
                 include_condensation=True, zero_opacities=(), transit_throughputs=None,
                 eclipse_throughputs=None, batch_size=None):
        self.data = data
        self.full = fit_info
        self.fit = _nuisance.reduce_fit_info(fit_info) if marginalize_nuisance else fit_info
        self.names = tuple(self.fit.fit_param_names)
        self.dim = len(self.names)
        if not self.dim:
            raise ValueError("SBI requires at least one sampled parameter")
        self.scalar = retriever._make_ln_like(
            data, self.fit, include_condensation, zero_opacities,
            transit_throughputs, eclipse_throughputs)
        self.batch = self.simulator = None
        if batch_size is not None:
            self.batch = retriever._batched_ln_like(
                *self.scalar.calculators, self.fit, data[1], data[2], data[4], data[5],
                zero_opacities, batch_size)
            # Simulations keep every nuisance coordinate explicit.
            self.simulator = retriever._batched_ln_like(
                *self.scalar.calculators, self.full, data[1], data[2], data[4], data[5],
                zero_opacities, batch_size)

    def physical(self, cube):
        cube = np.asarray(cube, float)
        if (cube.ndim != 2 or cube.shape[1] != self.dim or
                not np.all((cube > 0) & (cube < 1))):
            raise ValueError("Expected rows in the open sampled prior cube")
        return self.fit._from_unit_interval_batch(cube)

    def __call__(self, cube):
        rows = self.physical(cube)
        if self.batch is not None:
            return self.batch(rows)
        return np.array([self.scalar(row) for row in rows])
