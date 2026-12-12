import numpy as np
import pytest

from platon import _forward_model as fm
from platon._batched_forward_model import mapped_depths
from platon.constants import M_jup, R_jup, R_sun
from platon.TP_profile import Profile
from platon.transit_depth_calculator import TransitDepthCalculator


def test_padded_forward():
    calc = TransitDepthCalculator(include_opacities=["H2O"], downsample=100)
    calc.change_wavelength_bins(np.array([[1.1, 1.3], [1.3, 1.6]])*1e-6)
    data = calc.atm.device_data()
    for dual, chemistry in [(False, {}), (True, dict(logZ=None, CO_ratio=None,
                                                    gases=["H2O", "H2-He"],
                                                    vmrs=[.001, .999]))]:
        inputs = []
        expected = []
        for t in [900., 1200., 1100., 700., 1000.]:
            args = (Profile.isothermal(t), R_sun, M_jup, R_jup)
            options = dict(cloudtop_pressure=1e4, cloud_fraction=.4 if dual else 1,
                           **chemistry)
            ((cfg, pin, _),) = calc.compute_depths(*args, _prepare_only=True, **options)
            inputs.append(pin)
            core = fm.transit_depths_dual_core if dual else fm.transit_depths_core
            expected.append(np.asarray(core(cfg, data, pin)))
        for size in (1, 3):
            result = list(mapped_depths(cfg, data, inputs, dual=dual, batch_size=size))
            np.testing.assert_array_equal(result, expected)
    assert list(mapped_depths(cfg, data, [])) == []
    with pytest.raises(ValueError):
        list(mapped_depths(cfg, data, inputs, batch_size=0))
