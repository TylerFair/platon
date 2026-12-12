"""Small likelihood checks independent of opacity tables and sampler noise."""
import numpy as np
import pytest
from scipy.stats import norm

from platon.combined_retriever import CombinedRetriever


class Depths:
    def __init__(self, values):
        self.values = np.asarray(values, float)

    def compute_depths(self, *args, **kwargs):
        return None, self.values.copy(), None


def make_fit(**kwargs):
    return CombinedRetriever.get_default_fit_info(1, 1, 1, T=1200, **kwargs)


def test_explicit_blocks():
    fit = make_fit(transit_offsets={"a": (0, 2)}, eclipse_offsets={"a": (1, 2)},
                   transit_error_excesses={"s": (1, 3), "b": (3, 4)},
                   eclipse_error_excesses={"s": (0, 1)}, error_excess=.5)
    for name in ["a", "s", "b"]:
        fit.add_uniform_fit_param(name, 0, 5)
    args = ([1, 2, 3], Depths([1, 2, 3, 4]), Depths([-2, 1]), fit,
            np.ones(4), np.arange(1., 5), np.ones(2), np.ones(2))
    variance = np.array([1, 4+4, 9+4, 16+9, 1+4, 1]) + .5**2
    expected = norm.logpdf([1, 2, 2, 3, -3, 1], scale=np.sqrt(variance))
    retriever = CombinedRetriever()
    np.testing.assert_allclose(retriever._ln_like(*args, lnlike_per_point=True), expected)
    assert retriever._ln_like(*args) == pytest.approx(expected.sum())


@pytest.mark.parametrize("ranges", [
    {"s": (0, 3), "b": (2, 4)}, {"s": (-1, 1)}, {"s": (1, 1)},
    {"s": (0, 1.5)}, {"T": (0, 1)}, {"a": (0, 1)}])
def test_invalid_ranges(ranges):
    with pytest.raises(ValueError):
        make_fit(transit_error_excesses=ranges, eclipse_offsets={"a": (0, 1)})


@pytest.mark.parametrize("key", ["transit_offsets", "transit_error_excesses"])
def test_range_past_end(key):
    fit = make_fit(**{key: {"s": (0, 2)}})
    with pytest.raises(ValueError, match="s"):
        CombinedRetriever()._ln_like([], Depths([0]), None, fit, np.zeros(1),
                                     np.ones(1), None, None)
