import unittest
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from platon.TP_profile import Profile, layer_pressures
from platon.constants import M_jup, R_jup, R_sun, AU
from platon.params import NUM_LAYERS

class TestTPProfile(unittest.TestCase):
    def test_isothermal(self):
        profile = Profile.isothermal(1300)
        self.assertEqual(len(profile.pressures), NUM_LAYERS)
        self.assertEqual(len(profile.temperatures), NUM_LAYERS)
        self.assertTrue(np.all(profile.temperatures == 1300))

    def test_parametric(self):
        T0 = 1300
        P1 = 1e-3
        alpha1 = 0.3
        alpha2 = 0.5
        P3 = 1e4
        T3 = 2000
        profile = Profile.parametric(T0, P1, alpha1, alpha2, P3, T3)
        P = profile.pressures
        T = profile.temperatures
        P0 = np.min(P)

        upper = P < P1
        self.assertTrue(np.allclose(
            T[upper], T0 + np.log(P[upper] / P0)**2 / alpha1**2))
        self.assertTrue(np.all(T[P >= P3] == T3))

        # The middle layer is quadratic in ln(P) with curvature 1/alpha2**2,
        # and joins the upper layer at P1 and the isothermal layer at P3
        middle = (P >= P1) & (P < P3)
        quadratic = np.polyfit(np.log(P[middle]), T[middle], 2)
        self.assertTrue(np.isclose(quadratic[0], 1 / alpha2**2))
        T1 = T0 + np.log(P1 / P0)**2 / alpha1**2
        self.assertTrue(np.isclose(np.polyval(quadratic, np.log(P1)), T1))
        self.assertTrue(np.isclose(np.polyval(quadratic, np.log(P3)), T3))

    def test_raw_arrays(self):
        pressures = [1, 10, 100]
        temperatures = [500, 600, 700]
        profile = Profile(pressures, temperatures)
        self.assertTrue(np.array_equal(profile.pressures, pressures))
        self.assertTrue(np.array_equal(profile.temperatures, temperatures))
        self.assertIsNone(profile.profile_type)
        with self.assertRaises(ValueError):
            Profile([1, 10], [500, 600, 700])

        
    def test_suffixed_params(self):
        params = {"T": 1000, "T_transit": 1500}
        profile = Profile.from_params_dict(
            "isothermal", params, suffix="_transit")
        self.assertTrue(np.all(profile.temperatures == 1500))

        profile = Profile.from_params_dict("isothermal", params)
        self.assertTrue(np.all(profile.temperatures == 1000))

        # Unsuffixed values are the fallback when no suffixed version exists
        profile = Profile.from_params_dict("isothermal", {"T": 1000},
                                           suffix="_transit")
        self.assertTrue(np.all(profile.temperatures == 1000))

    def test_radiative_solution(self):
        # Parameters from Table 1 of http://iopscience.iop.org/article/10.1088/0004-637X/775/2/137/pdf
        p = Profile.radiative_solution(5040, 0.756*R_sun, 0.031 * AU, 0.885*M_jup, R_jup, 1, np.log10(3e-3), np.log10(1.58e-1), np.log10(1.58e-1), 0.5, 100)

        # Compare to Figure 2 of aforementioned paper
        is_upper_atm = np.logical_and(p.pressures > 0.1, p.pressures < 1e3)
        self.assertTrue(np.all(p.temperatures[is_upper_atm] > 1000))
        self.assertTrue(np.all(p.temperatures[is_upper_atm] < 1100))

        is_lower_atm = np.logical_and(p.pressures > 1e5, p.pressures < 3e6)
        self.assertTrue(np.all(p.temperatures[is_lower_atm] > 1600))
        self.assertTrue(np.all(p.temperatures[is_lower_atm] < 1700))

        self.assertTrue(np.all(np.diff(p.temperatures) > 0))


    def test_isothermal_above_default_top(self):
        """On a grid extending above the default top (1e-4 Pa), every
        family keeps its default-grid values and is constant above 1e-4 Pa
        at its 1e-4 Pa temperature; Guillot and radiative_solution are in
        their optically thin limit there (constant to well under 1 K)."""
        default = layer_pressures()
        top = np.geomspace(1e-7, 1e-4, 25)[:-1]
        grid = np.concatenate([top, default])
        guillot = dict(T_star=5800, Rs=R_sun, a=0.05 * AU, Mp=M_jup, Rp=R_jup, beta=1.0,
                       log_k_th=-2.5, log_gamma=0.5, T_int=100)
        profiles = [Profile.isothermal(1300), Profile.two_point(700, 1500),
                    Profile.two_point(1500, 700),
                    Profile.parametric(900, 0.01, 0.1, 0.5, 1e5, 1600),
                    Profile.parametric(900, 1e-6, 0.2, 0.5, 1e5, 1600),   # P1 above P0
                    Profile.parametric(1300, 1e-3, 0.3, 0.5, 1e4, 2000),
                    Profile.guillot(**guillot),
                    Profile.radiative_solution(5040, 0.756 * R_sun, 0.031 * AU, 0.885 * M_jup,
                                               R_jup, 1, np.log10(3e-3), np.log10(1.58e-1),
                                               np.log10(1.58e-1), 0.5, 100)]
        for profile in profiles:
            extended = profile.resampled(grid).temperatures
            np.testing.assert_array_equal(extended[len(top):], profile.temperatures,
                                          err_msg=profile.profile_type)
            if profile.profile_type in ("guillot", "radiative_solution"):
                np.testing.assert_allclose(extended[:len(top)], profile.temperatures[0],
                                           atol=0.1, err_msg=profile.profile_type)
            else:
                np.testing.assert_array_equal(extended[:len(top)], profile.temperatures[0],
                                              err_msg=profile.profile_type)
        # The parametric upper layer is not continued above its anchor
        # (which would give 900 + ln(1e-3)**2 / 0.1**2 = 5672 K at 1e-7 Pa)
        hot = Profile.parametric(900, 0.01, 0.1, 0.5, 1e5, 1600)
        self.assertEqual(hot.resampled(layer_pressures(125, 1e-7)).temperatures[0], 900)
        self.assertEqual(hot.resampled(grid).temperatures.max(), hot.temperatures.max())
        # P1 above P0: continuous across 1e-4 Pa, joining the middle layer
        fine = np.geomspace(1e-7, 1e8, 3001)
        T = Profile.parametric(900, 1e-6, 0.2, 0.5, 1e5, 1600).resampled(fine).temperatures
        self.assertLess(np.max(np.abs(np.diff(T))), 5)

    def test_from_arrays_resampled_from_given_arrays(self):
        """from_arrays keeps arrays that extend above the default top and
        re-interpolates them (not their default-grid copy) on other grids;
        it is constant beyond the arrays' ends."""
        P = np.geomspace(1e-7, 1e8, 61)
        T = 1000 + 300 * np.sin(np.log10(P))
        grid = np.geomspace(1e-7, 1e8, 125)
        resampled = Profile.from_arrays(P, T).resampled(grid)
        np.testing.assert_allclose(resampled.temperatures,
                                   np.interp(np.log10(grid), np.log10(P), T), rtol=1e-12)
        self.assertEqual(resampled.profile_type, "arrays")
        short = Profile.from_arrays(layer_pressures(), np.linspace(800, 1600, NUM_LAYERS))
        np.testing.assert_array_equal(short.resampled(grid).temperatures[grid <= 1e-4], 800)

if __name__ == '__main__':
    unittest.main()
    
