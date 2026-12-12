import numpy as np
import pytest

from platon.timing import _half_boundary, calibrate_time_shifts


def test_uniform_half_disk_boundary():
    r = .12
    x = np.array([-1., 0., 1.])
    leading = _half_boundary(x, np.zeros_like(x), r, "quadratic", 0, 0)
    np.testing.assert_allclose(leading, [2*r*np.arccos(r/2)/np.pi, r, 0], atol=1e-12)


@pytest.mark.parametrize("period,a,b,r,c,d,window,cadence,expected", [
    (4.05528043, 11.3889917, .44986069, .14448737, .618402, .262571,
     (-16549, 13056), 30, 3138.7214),
    (3.9502001, 7.24680496, .19696266, .10730843, .362535, .313652,
     (-13791, 12591), 19.866, 4909.8414),
    (5.50802941, 16.5433393, .3875518, .1367355, .662329, .673615,
     (-11064.51, 10029), 54.93059, 2939.3008)])
def test_campaign_response(period, a, b, r, c, d, window, cadence, expected):
    # 2026-10-24 campaign, first Rreference bin in WASP-39 PRISM,
    # WASP-94 G395H NRS1, HAT-P-18 SOSS order 1 respectively. Approximate
    # the retained timestamps with a regular grid and fixed limb darkening.
    pytest.importorskip("batman")
    value = calibrate_time_shifts(period, a, r, [c, d], b=b, window=window,
                                  cadence=cadence, law="power2", fit_trend=True)
    np.testing.assert_allclose(value, [expected], rtol=.01)


def test_exposure_and_geometry():
    pytest.importorskip("batman")
    times = np.arange(-8000, 8000, 100.)
    kwargs = dict(period=4., a_rs=12., rp_rs=.1, limb_darkening=[[.3, .2], [.6, .1]],
                  exposure=100.)
    result = calibrate_time_shifts(**kwargs, b=.4, times=times, subsamples=11)
    other = calibrate_time_shifts(**kwargs, inc=np.degrees(np.arccos(.4/12)),
                                  window=(-8000, 8000), cadence=100., subsamples=21)
    np.testing.assert_allclose(result, other, rtol=2e-4)
    assert result[0] != result[1] and min(result) > 0
    with pytest.raises(ValueError):
        calibrate_time_shifts(**kwargs, b=2., times=times)
    with pytest.raises(ValueError):
        calibrate_time_shifts(**kwargs, b=.4, times=times[:5])
