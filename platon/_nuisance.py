"""Independent Gaussian depth errors and per-dataset nuisance parameters."""
import numpy as np


def register_ranges(params):
    """Allow a name across datasets only for the same type of nuisance."""
    registered = {}
    for kind in ("transit", "eclipse"):
        for field in ("offsets", "error_excesses"):
            ranges = params[kind + "_" + field] or {}
            for name, bounds in ranges.items():
                if name in params and registered.get(name) != field:
                    raise ValueError(f"{name} conflicts with an existing parameter")
                if (np.shape(bounds) != (2,) or
                        not all(isinstance(i, (int, np.integer)) for i in bounds)
                        or not 0 <= bounds[0] < bounds[1]):
                    raise ValueError(f"Range for {name} must have integer 0 <= start < end")
                params[name] = 0
                registered[name] = field
            ordered = sorted(ranges.values(), key=lambda pair: pair[0])
            if any(left[1] > right[0] for left, right in zip(ordered, ordered[1:])):
                raise ValueError(f"{kind} {field} overlap")


def residual_block(kind, model, data, errors, params):
    """Apply offsets to model in place and return residuals and variances."""
    variance = np.asarray(errors, float)**2 + params["error_excess"]**2
    for field in ("offsets", "error_excesses"):
        for name, (start, end) in (params.get(kind + "_" + field) or {}).items():
            if end > len(data):
                raise ValueError(f"Range for {name} exceeds {kind} data length")
            if field == "offsets":
                model[start:end] += params[name]
            else:
                variance[start:end] += params[name]**2
    return model - data, variance


def pointwise(residual, variance):
    return -0.5 * (residual**2 / variance + np.log(2 * np.pi * variance))
