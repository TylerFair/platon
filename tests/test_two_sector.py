import unittest

import numpy as np
from scipy.special import expn

from platon.constants import AU, G, M_jup, R_jup, R_sun
from platon.fit_info import FitInfo
from platon.terminator import TerminatorSector, TwoSectorTerminator
from platon.TP_profile import Profile
from platon.transit_depth_calculator import TransitDepthCalculator


def isothermal(T):
    return Profile.isothermal(T)


# Star and orbit for Guillot profiles: beta = 1 gives T_irr ~ 1290 K
T_STAR = 6000
A_ORBIT = 0.05 * AU


def guillot(beta, log_gamma, log_k_th=-2, T_int=150, Rs=R_sun):
    return Profile.guillot(T_STAR, Rs, A_ORBIT, M_jup, R_jup, beta,
                           log_k_th, log_gamma, T_int)


class TestTwoSectorTypes(unittest.TestCase):
    def test_time_shifts_require_coefficients(self):
        from platon.combined_retriever import CombinedRetriever
        model = TwoSectorTerminator(TerminatorSector(isothermal(900)),
                                    TerminatorSector(isothermal(1400)))
        for coefficients in (None, np.ones(3)):
            with self.assertRaises(ValueError):
                CombinedRetriever.get_default_fit_info(
                    R_sun, M_jup, R_jup, transit_terminator=model, time_shifts=np.zeros(2),
                    time_shift_errors=np.ones(2), time_shift_coefficients=coefficients)

    def test_guillot_equation_and_units(self):
        beta = 1.1
        log_gamma = -1
        log_k_th = -3  # m^2/kg
        T_int = 150
        profile = Profile.guillot(
            T_STAR, R_sun, A_ORBIT, M_jup, R_jup, beta, log_k_th, log_gamma,
            T_int)

        T_irr = beta * T_STAR * np.sqrt(R_sun / (2 * A_ORBIT))
        gamma = 10**log_gamma
        tau = profile.pressures * 10**log_k_th / (G * M_jup / R_jup**2)
        incoming = 2 / 3 + 2 / (3 * gamma) * (
            1 + (gamma * tau / 2 - 1) * np.exp(-gamma * tau))
        incoming += 2 * gamma / 3 * (1 - tau**2 / 2) * \
            expn(2, gamma * tau)
        expected = (
            3 / 4 * T_int**4 * (tau + 2 / 3) +
            3 / 4 * T_irr**4 * incoming)**0.25

        np.testing.assert_allclose(profile.temperatures, expected)
        self.assertEqual(profile.profile_type, "guillot")
        self.assertTrue(np.all(np.isfinite(profile.temperatures)))

    def test_guillot_is_single_channel_radiative_solution(self):
        profile = guillot(1.1, -1, log_k_th=-3)
        radiative = Profile.radiative_solution(
            T_STAR, R_sun, A_ORBIT, M_jup, R_jup, 1.1, -3, -1, None, 0, 150)
        np.testing.assert_allclose(
            profile.temperatures, radiative.temperatures, rtol=1e-12)

    def test_guillot_retrieval_defaults_and_reconstruction(self):
        model = TwoSectorTerminator(
            TerminatorSector(guillot(0.9, -1.2), 1e3),
            TerminatorSector(guillot(1.25, -0.6), 1e6), 0.4)
        defaults = model.retrieval_defaults()
        self.assertEqual(defaults["sector1.beta"], 0.9)
        self.assertEqual(defaults["sector2.beta"], 1.25)
        self.assertEqual(defaults["a"], A_ORBIT)

        rebuilt = model.from_params(defaults)
        for original, sector in ((model.cold, rebuilt.cold),
                                 (model.hot, rebuilt.hot)):
            np.testing.assert_array_equal(
                sector.profile.temperatures, original.profile.temperatures)

        # Cold and hot are ordered by temperature, and must share the star and orbit
        with self.assertRaises(ValueError):
            TwoSectorTerminator(TerminatorSector(guillot(1.25, -1)),
                                TerminatorSector(guillot(0.9, -1)))
        with self.assertRaises(ValueError):
            TwoSectorTerminator(TerminatorSector(guillot(0.9, -1)),
                                TerminatorSector(guillot(1.25, -1, Rs=0.9 * R_sun)))

    def test_retrieval_defaults_and_reconstruction(self):
        model = TwoSectorTerminator(
            TerminatorSector(isothermal(900), 1e3, 10, 6, 0.3),
            TerminatorSector(isothermal(1400), 1e6, 0.1, 2, 0.8),
            0.4)
        defaults = model.retrieval_defaults()
        rebuilt = model.from_params(defaults)

        self.assertEqual(defaults["sector1.T"], 900)
        self.assertEqual(defaults["sector2.T"], 1400)
        self.assertEqual(defaults["sector1.cloud_fraction"], 0.3)
        self.assertEqual(defaults["sector2.cloud_fraction"], 0.8)
        self.assertEqual(rebuilt.cold_fraction, 0.4)
        self.assertEqual(rebuilt.cold.cloudtop_pressure, 1e3)
        self.assertEqual(rebuilt.hot.scattering_factor, 0.1)
        for cold_leads in (True, False):
            model = TwoSectorTerminator(model.cold, model.hot, 0.4, cold_leads)
            rebuilt = model.from_params(model.retrieval_defaults())
            self.assertEqual(rebuilt.cold_leads, cold_leads)
            self.assertAlmostEqual(rebuilt.cold_fraction, 0.4)
            self.assertEqual(rebuilt.cold.cloudtop_pressure, 1e3)
            self.assertEqual(rebuilt.hot.scattering_factor, 0.1)
            self.assertEqual(rebuilt.cold.cloud_fraction, 0.3)
            self.assertEqual(rebuilt.hot.cloud_fraction, 0.8)

    def test_cold_and_hot_are_ordered(self):
        with self.assertRaises(ValueError):
            TwoSectorTerminator(
                TerminatorSector(isothermal(1500)),
                TerminatorSector(isothermal(1000)))

    def test_ordered_uniform_prior(self):
        model = TwoSectorTerminator(
            TerminatorSector(isothermal(900)),
            TerminatorSector(isothermal(1400)))
        fit_info = FitInfo(model.retrieval_defaults())
        fit_info.add_ordered_uniform_fit_params(
            "sector1.T", "sector2.T", 500, 2000)

        transformed = fit_info._from_unit_interval_array([0.9, 0.1])
        self.assertLess(transformed[0], transformed[1])
        walkers = fit_info._generate_rand_param_arrays(100)
        self.assertTrue(np.all(walkers[:, 0] <= walkers[:, 1]))
        self.assertFalse(fit_info._within_limits([1500, 1000]))
        self.assertEqual(fit_info._ln_prior([1500, 1000]), -np.inf)

    def test_retrieval_configuration(self):
        try:
            from platon.combined_retriever import CombinedRetriever
        except ModuleNotFoundError as error:
            self.skipTest(str(error))
        model = TwoSectorTerminator(
            TerminatorSector(isothermal(900), 1e3, 10, 6),
            TerminatorSector(isothermal(1400), 1e6, 1, 4))
        fit_info = CombinedRetriever.get_default_fit_info(
            R_sun, M_jup, R_jup, T=None, transit_terminator=model)
        fit_info.add_uniform_fit_param("sector1.T", 500, 2000)
        fit_info.add_uniform_fit_param("sector2.T", 500, 2000)
        fit_info.add_uniform_fit_param("sector1.fraction", 0, 1)

        self.assertIs(
            fit_info.all_params["transit_terminator"].best_guess, model)
        self.assertIn("sector1.log_cloudtop_P", fit_info.all_params)
        self.assertIn("sector2.log_scatt_factor", fit_info.all_params)

    def test_colder_sector_is_labelled_cold(self):
        from platon.combined_retriever import CombinedRetriever
        from platon.terminator import label_by_temperature
        model = TwoSectorTerminator(
            TerminatorSector(isothermal(900), 1e3, 10, 6, 0.3),
            TerminatorSector(isothermal(1400), 1e6, 0.1, 2, 0.8), 0.3)
        params = model.retrieval_defaults()
        # sector1 hotter: the whole sector moves, with its share
        params.update({"sector1.T": 1600., "sector2.T": 800.})
        rebuilt = model.from_params(params)
        self.assertEqual(rebuilt.cold.profile.profile_params["T"], 800.)
        self.assertEqual(rebuilt.cold.cloudtop_pressure, 1e6)
        self.assertEqual(rebuilt.hot.scattering_factor, 10)
        self.assertEqual(rebuilt.cold.cloud_fraction, 0.8)
        self.assertEqual(rebuilt.hot.cloud_fraction, 0.3)
        self.assertAlmostEqual(rebuilt.cold_fraction, 0.7)
        self.assertFalse(rebuilt.cold_leads)

        fit_info = CombinedRetriever.get_default_fit_info(
            R_sun, M_jup, R_jup, T=None, transit_terminator=model)
        for name in ("sector1.T", "sector2.T"):
            fit_info.add_uniform_fit_param(name, 300, 3000)
        fit_info.add_uniform_fit_param("sector1.fraction", 0, 1)
        fit_info.add_uniform_fit_param("sector1.log_cloudtop_P", 0, 7)
        fit_info.add_uniform_fit_param("sector2.log_cloudtop_P", 0, 7)
        fit_info.add_uniform_fit_param("sector1.cloud_fraction", 0, 1)
        fit_info.add_uniform_fit_param("sector2.cloud_fraction", 0, 1)
        names, labelled = label_by_temperature(
            fit_info, [[800., 2000., .2, 2., 5., .3, .8],
                       [2500., 1000., .9, 4., 6., .3, .8]])
        self.assertEqual(names, ["cold.T", "hot.T", "cold_fraction",
                                 "cold.log_cloudtop_P", "hot.log_cloudtop_P",
                                 "cold.cloud_fraction", "hot.cloud_fraction"])
        np.testing.assert_allclose(labelled, [[800., 2000., .2, 2., 5., .3, .8],
                                              [1000., 2500., .1, 6., 4., .8, .3]])

    def test_guillot_sectors_are_compared_by_temperature_not_beta(self):
        from platon.terminator import sector_temperature
        # Higher beta, but a larger log_gamma deposits the starlight higher up
        low_beta, high_beta = guillot(1.0, -2.5), guillot(1.05, 0.5)
        self.assertGreater(sector_temperature(low_beta), sector_temperature(high_beta))
        model = TwoSectorTerminator(TerminatorSector(high_beta), TerminatorSector(low_beta))
        params = model.retrieval_defaults()
        params.update({"sector1.beta": 1.0, "sector1.log_gamma": -2.5,
                       "sector2.beta": 1.05, "sector2.log_gamma": 0.5})
        self.assertEqual(model.from_params(params).cold.profile.profile_params["beta"], 1.05)


class TestTwoSectorForwardModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.Rs = R_sun
        cls.Mp = M_jup
        cls.Rp = R_jup
        cls.calculator = TransitDepthCalculator()
        cls.calculator.change_wavelength_bins(
            1e-6 * np.array([[0.8, 1.0], [1.1, 1.4], [3.5, 4.5]]))

    def test_parametric_retrieval(self):
        from platon.combined_retriever import CombinedRetriever
        model = TwoSectorTerminator(
            TerminatorSector(Profile.parametric(900, 1e2, 1, 1, 1e6, 1500)),
            TerminatorSector(Profile.parametric(1200, 1e2, 1, 1, 1e6, 1800)), 0.4)
        defaults = model.retrieval_defaults()
        self.assertEqual(defaults["sector1.log_P1"], 2)
        self.assertEqual(defaults["sector2.log_P3"], 6)
        for cold_leads in (True, False):
            original = TwoSectorTerminator(model.cold, model.hot, 0.4, cold_leads)
            rebuilt = model.from_params(original.retrieval_defaults())
            self.assertEqual(rebuilt.cold_leads, cold_leads)
            self.assertAlmostEqual(rebuilt.cold_fraction, 0.4)
            for label in ("cold", "hot"):
                np.testing.assert_array_equal(
                    getattr(rebuilt, label).profile.temperatures,
                    getattr(original, label).profile.temperatures)
        retriever = CombinedRetriever()
        fit_info = retriever.get_default_fit_info(
            self.Rs, self.Mp, self.Rp, transit_terminator=model)
        for label in ("sector1", "sector2"):
            for name in ("T0", "log_P1", "alpha1", "alpha2", "log_P3", "T3"):
                value = defaults[f"{label}.{name}"]
                fit_info.add_uniform_fit_param(f"{label}.{name}", value * 0.9, value * 1.1)
        retriever._validate_params(fit_info, self.calculator)
        _, depths, _ = self.calculator.compute_depths(model, self.Rs, self.Mp, self.Rp)
        self.assertTrue(np.isfinite(retriever._ln_like(
            [defaults[name] for name in fit_info.fit_param_names],
            self.calculator, None, fit_info, depths, np.full_like(depths, 1e-5), None, None)))

    def test_haze_slope_limit(self):
        from platon.combined_retriever import CombinedRetriever
        retriever = CombinedRetriever()
        one_d = retriever.get_default_fit_info(self.Rs, self.Mp, self.Rp, T=1000)
        one_d.add_uniform_fit_param("scatt_slope", -2, 15)
        retriever._validate_params(one_d, self.calculator)
        steep = retriever.get_default_fit_info(self.Rs, self.Mp, self.Rp, T=1000)
        steep.add_uniform_fit_param("scatt_slope", -2, 20)
        with self.assertRaisesRegex(ValueError, "scatt_slope upper limit 20"):
            retriever._validate_params(steep, self.calculator)
        model = TwoSectorTerminator(
            TerminatorSector(Profile.parametric(900, 1e2, 1, 1, 1e6, 1500)),
            TerminatorSector(Profile.parametric(1200, 1e2, 1, 1, 1e6, 1800)), 0.4)
        two = retriever.get_default_fit_info(self.Rs, self.Mp, self.Rp, transit_terminator=model)
        two.add_uniform_fit_param("sector2.scatt_slope", -2, 15.5)
        with self.assertRaisesRegex(ValueError, "sector2.scatt_slope upper limit 15.5"):
            retriever._validate_params(two, self.calculator)

    def test_weighted_depths_and_full_output(self):
        cold = TerminatorSector(isothermal(900), 1e3, 100, 6, 0.3)
        hot = TerminatorSector(isothermal(1400), 1e6, 0.1, 2, 0.8)
        model = TwoSectorTerminator(cold, hot, 0.3)

        _, cold_depths, cold_info = self.calculator.compute_depths(
            cold.profile, self.Rs, self.Mp, self.Rp,
            cloudtop_pressure=cold.cloudtop_pressure,
            cloud_fraction=cold.cloud_fraction,
            scattering_factor=cold.scattering_factor,
            scattering_slope=cold.scattering_slope, full_output=True)
        _, hot_depths, hot_info = self.calculator.compute_depths(
            hot.profile, self.Rs, self.Mp, self.Rp,
            cloudtop_pressure=hot.cloudtop_pressure,
            cloud_fraction=hot.cloud_fraction,
            scattering_factor=hot.scattering_factor,
            scattering_slope=hot.scattering_slope, full_output=True)
        _, depths, info = self.calculator.compute_depths(
            model, self.Rs, self.Mp, self.Rp, full_output=True)

        np.testing.assert_allclose(
            depths, 0.3 * cold_depths + 0.7 * hot_depths)
        np.testing.assert_allclose(
            info["unbinned_depths"],
            0.3 * cold_info["unbinned_depths"] +
            0.7 * hot_info["unbinned_depths"])
        self.assertEqual(info["cold_fraction"], 0.3)
        self.assertEqual(set(info["sectors"]), {"cold", "hot"})
        np.testing.assert_allclose(info["cold_depths"], cold_depths)
        np.testing.assert_allclose(info["hot_depths"], hot_depths)
        self.assertFalse(np.array_equal(
            info["sectors"]["cold"]["radii"],
            info["sectors"]["hot"]["radii"]))
        _, depths, info = self.calculator.compute_depths(
            model, self.Rs, self.Mp, self.Rp)
        for sector, name in ((cold, "cold_depths"), (hot, "hot_depths")):
            _, expected, _ = self.calculator.compute_depths(
                sector.profile, self.Rs, self.Mp, self.Rp,
                cloudtop_pressure=sector.cloudtop_pressure,
                cloud_fraction=sector.cloud_fraction,
                scattering_factor=sector.scattering_factor,
                scattering_slope=sector.scattering_slope)
            np.testing.assert_array_equal(info[name], expected)
        np.testing.assert_array_equal(
            depths, 0.3 * info["cold_depths"] + 0.7 * info["hot_depths"])

    def test_per_sector_vmrs(self):
        gases = ["H2O", "CO", "H2"]
        cold = TerminatorSector(isothermal(900), vmrs=[0.01, 0.001, 0.989])
        hot = TerminatorSector(isothermal(1400), vmrs=[0.0001, 0.02, 0.9799])
        model = TwoSectorTerminator(cold, hot, 0.3)
        args = (self.Rs, self.Mp, self.Rp)
        _, first, _ = self.calculator.compute_depths(
            cold.profile, *args, logZ=None, CO_ratio=None, gases=gases, vmrs=cold.vmrs)
        _, second, _ = self.calculator.compute_depths(
            hot.profile, *args, logZ=None, CO_ratio=None, gases=gases, vmrs=hot.vmrs)
        _, depths, _ = self.calculator.compute_depths(
            model, *args, logZ=None, CO_ratio=None, gases=gases, vmrs=[0.001, 0.001, 0.998])
        np.testing.assert_array_equal(depths, 0.3 * first + 0.7 * second)

    def test_per_sector_free_retrieval(self):
        from platon.combined_retriever import CombinedRetriever
        from platon.terminator import label_by_temperature
        retriever = CombinedRetriever()
        gases = ["H2O", "CO", "H2"]
        vmrs = np.array([[0.01, 0.001, 0.989], [0.0001, 0.02, 0.9799]])
        model = TwoSectorTerminator(
            TerminatorSector(isothermal(900), vmrs=vmrs[0]),
            TerminatorSector(isothermal(1400), vmrs=vmrs[1]))
        _, depths, _ = self.calculator.compute_depths(
            model, self.Rs, self.Mp, self.Rp, logZ=None, CO_ratio=None, gases=gases)
        for kind in ("log", "clr"):
            fit_info = retriever.get_default_fit_info(
                self.Rs, self.Mp, self.Rp, transit_terminator=model,
                logZ=None, CO_ratio=None, fit_vmr=kind == "log", fit_clr=kind == "clr")
            for name in ("sector1.T", "sector2.T"):
                fit_info.add_uniform_fit_param(name, 500, 2000)
            if kind == "log":
                fit_info.add_gases_vmr(gases, 1e-8, 1, per_sector=True)
                abundances = np.log10(vmrs[:, :-1])
            else:
                fit_info.add_gases_clr(gases, per_sector=True)
                abundances = (np.log(vmrs) - np.log(vmrs).mean(axis=1)[:, None])[:, :-1]
            params = np.r_[900, 1400, abundances.ravel()]
            args = (self.calculator, None, fit_info, depths, np.full_like(depths, 1e-6), None, None)
            retriever._validate_params(fit_info, self.calculator)
            with self.assertRaisesRegex(ValueError, "transit depths only"):
                retriever._ln_like(params, *args[:-2], depths, depths)
            truth = retriever._ln_like(params, *args)
            self.assertTrue(np.isfinite(truth))
            swapped = np.r_[params[:2], abundances[::-1].ravel()]
            self.assertLess(retriever._ln_like(swapped, *args), truth)
            swapped[:2] = params[1::-1]
            self.assertAlmostEqual(retriever._ln_like(swapped, *args), truth)
            names, labelled = label_by_temperature(fit_info, [swapped])
            self.assertEqual(names, ["cold.T", "hot.T"] + [
                f"{label}.{kind}_{gas}" for label in ("cold", "hot") for gas in gases[:-1]])
            np.testing.assert_allclose(labelled[0], params)
            for start in (2, 4):
                outside = params.copy()
                outside[start:start + 2] = -0.1 if kind == "log" else -15
                self.assertTrue(fit_info._within_limits(outside))
                self.assertEqual(retriever._ln_like(outside, *args), -np.inf)

    def test_per_sector_gases_on_equilibrium(self):
        from platon.combined_retriever import CombinedRetriever
        retriever = CombinedRetriever()
        vmrs = np.array([[1e-2], [1e-8]])
        model = TwoSectorTerminator(TerminatorSector(isothermal(900), vmrs=vmrs[0]),
                                    TerminatorSector(isothermal(1400), vmrs=vmrs[1]))
        args = (self.Rs, self.Mp, self.Rp)
        _, depths, _ = self.calculator.compute_depths(model, *args, logZ=1, CO_ratio=0.5, gases=["SO2"])
        sectors = [self.calculator.compute_depths(s.profile, *args, logZ=1, CO_ratio=0.5, gases=["SO2"],
                                                  vmrs=s.vmrs)[1] for s in (model.cold, model.hot)]
        np.testing.assert_array_equal(depths, 0.5 * sectors[0] + 0.5 * sectors[1])
        _, equilibrium, _ = self.calculator.compute_depths(model.cold.profile, *args, logZ=1, CO_ratio=0.5)
        self.assertGreater(np.max(np.abs(sectors[0] - equilibrium)), 1e-6)

        fit_info = retriever.get_default_fit_info(
            self.Rs, self.Mp, self.Rp, transit_terminator=model, logZ=1, CO_ratio=0.5, fit_vmr=True)
        for name in ("sector1.T", "sector2.T"):
            fit_info.add_uniform_fit_param(name, 500, 2000)
        fit_info.add_gases_vmr(["SO2"], 1e-12, 1e-1, per_sector=True)
        self.assertEqual(fit_info.fit_param_names[2:], ["sector1.log_SO2", "sector2.log_SO2"])
        params = np.r_[900, 1400, np.log10(vmrs).ravel()]
        lnlike = lambda p: retriever._ln_like(
            p, self.calculator, None, fit_info, depths, np.full_like(depths, 1e-6), None, None)
        self.assertTrue(np.isfinite(lnlike(params)))
        self.assertLess(lnlike(np.r_[params[:2], params[:1:-1]]), lnlike(params))

    def test_identical_and_endpoint_sectors(self):
        sector = TerminatorSector(isothermal(1100), 1e4, 3, 4)
        _, expected, _ = self.calculator.compute_depths(
            sector.profile, self.Rs, self.Mp, self.Rp,
            cloudtop_pressure=sector.cloudtop_pressure,
            scattering_factor=sector.scattering_factor)
        for fraction in (0, 0.4, 1):
            model = TwoSectorTerminator(sector, sector, fraction)
            _, actual, _ = self.calculator.compute_depths(
                model, self.Rs, self.Mp, self.Rp)
            np.testing.assert_allclose(actual, expected)

    def test_guillot_sectors_and_cloud_fraction_error(self):
        cold_profile = guillot(0.9, -1)
        hot_profile = guillot(1.25, -0.5)
        model = TwoSectorTerminator(
            TerminatorSector(cold_profile),
            TerminatorSector(hot_profile), 0.5)

        _, depths, _ = self.calculator.compute_depths(
            model, self.Rs, self.Mp, self.Rp)
        self.assertTrue(np.all(np.isfinite(depths)))
        with self.assertRaises(ValueError):
            self.calculator.compute_depths(
                model, self.Rs, self.Mp, self.Rp, cloud_fraction=0.5)

    def test_guillot_sectors_share_quench_pressure(self):
        cold_profile = guillot(0.85, -1.2)
        hot_profile = guillot(1.3, -0.4)
        cold = TerminatorSector(cold_profile)
        hot = TerminatorSector(hot_profile)
        model = TwoSectorTerminator(cold, hot, 0.4)
        P_quench = 1e5

        _, cold_depths, _ = self.calculator.compute_depths(
            cold_profile, self.Rs, self.Mp, self.Rp, P_quench=P_quench)
        _, hot_depths, _ = self.calculator.compute_depths(
            hot_profile, self.Rs, self.Mp, self.Rp, P_quench=P_quench)
        _, depths, info = self.calculator.compute_depths(
            model, self.Rs, self.Mp, self.Rp,
            P_quench=P_quench, full_output=True)

        # The forward model runs in float32 on the GPU, and the two-sector
        # call compiles its own kernels, which can round differently from
        # those of the single-sector calls (observed: ~1 float32 ulp)
        np.testing.assert_allclose(
            depths, 0.4 * cold_depths + 0.6 * hot_depths, rtol=1e-6)
        for sector_info in info["sectors"].values():
            above = sector_info["P_profile"] <= P_quench
            for abundance in sector_info["atm_abundances"].values():
                np.testing.assert_allclose(
                    abundance[above], abundance[above][0], rtol=1e-5)

    def test_retrieval_likelihood_with_fixed_and_free_fraction(self):
        try:
            from platon.combined_retriever import CombinedRetriever
        except ModuleNotFoundError as error:
            self.skipTest(str(error))

        model = TwoSectorTerminator(
            TerminatorSector(isothermal(900), 1e3, 10, 6, 0.3),
            TerminatorSector(isothermal(1400), 1e6, 1, 4, 0.8), 0.5)
        _, depths, _ = self.calculator.compute_depths(
            model, self.Rs, self.Mp, self.Rp)
        errors = np.full_like(depths, 1e-5)
        retriever = CombinedRetriever()

        for fit_fraction in (False, True):
            fit_info = retriever.get_default_fit_info(
                self.Rs, self.Mp, self.Rp, T=None,
                transit_terminator=model)
            fit_info.add_uniform_fit_param("sector1.T", 500, 2000)
            fit_info.add_uniform_fit_param("sector2.T", 500, 2000)
            if fit_fraction:
                fit_info.add_uniform_fit_param("sector1.fraction", 0, 1)
            for name in ("sector1.cloud_fraction", "sector2.cloud_fraction"):
                fit_info.add_gaussian_fit_param(name, 0.2)
            retriever._validate_params(fit_info, self.calculator)
            params = np.array([
                fit_info.all_params[name].best_guess
                for name in fit_info.fit_param_names])
            log_likelihood = retriever._ln_like(
                params, self.calculator, None, fit_info,
                depths, errors, None, None)
            self.assertTrue(np.isfinite(log_likelihood))
            for name in ("sector1.cloud_fraction", "sector2.cloud_fraction"):
                for value in (-0.1, 1.1):
                    outside = params.copy()
                    outside[fit_info.fit_param_names.index(name)] = value
                    self.assertEqual(retriever._ln_like(
                        outside, self.calculator, None, fit_info,
                        depths, errors, None, None), -np.inf)

    def test_time_shift_retrieval(self):
        from platon.combined_retriever import CombinedRetriever
        from platon.terminator import label_by_temperature
        retriever = CombinedRetriever()
        for cold_leads in (True, False):
            model = TwoSectorTerminator(
                TerminatorSector(isothermal(900), 1e3, cloud_fraction=0.6),
                TerminatorSector(isothermal(1400), 1e6, cloud_fraction=0.3), cold_leads=cold_leads)
            _, depths, info = self.calculator.compute_depths(
                model, self.Rs, self.Mp, self.Rp)
            self.assertEqual(set(info), {"cold_depths", "hot_depths"})
            leading, trailing = info["cold_depths"], info["hot_depths"]
            if not cold_leads:
                leading, trailing = trailing, leading
            coefficients = np.linspace(2.8e3, 3e3, len(depths))
            shifts = coefficients * (np.sqrt(trailing) - np.sqrt(leading))
            errors = np.full_like(depths, 1e-5)
            fit_info = retriever.get_default_fit_info(
                self.Rs, self.Mp, self.Rp, transit_terminator=model,
                time_shifts=shifts + 7, time_shift_errors=np.ones_like(shifts),
                a=A_ORBIT, time_shift_coefficients=coefficients,
                transit_offsets={"depth_offset": (0, len(depths))},
                time_shift_offsets={"t0_offset": (0, len(depths))})
            for name in ("sector1.T", "sector2.T"):
                fit_info.add_uniform_fit_param(name, 500, 2000)
            fit_info.add_uniform_fit_param("t0_offset", -20, 20)
            fit_info.all_params["depth_offset"].best_guess = 3e-5
            retriever._validate_params(fit_info, self.calculator)
            params = [fit_info._get(name) for name in fit_info.fit_param_names]
            names, labelled = label_by_temperature(fit_info, [params])
            self.assertEqual(names, ["morning.T", "evening.T", "t0_offset"])
            np.testing.assert_array_equal(labelled, [params])
            args = (self.calculator, None, fit_info, depths + 3e-5, errors, None, None)
            wrong = retriever._ln_like(params, *args)
            params[-1] = 7
            truth = retriever._ln_like(params, *args)
            self.assertTrue(np.isfinite(truth))
            self.assertAlmostEqual(truth - wrong, len(shifts) * 7**2 / 2)
            _, best, _, _, _ = retriever._ln_like(params, *args, ret_best_fit=True)
            np.testing.assert_allclose(best["time_shifts"], shifts + 7)
            leading, trailing = best["cold_depths"], best["hot_depths"]
            if not cold_leads:
                leading, trailing = trailing, leading
            np.testing.assert_allclose(best["time_shifts"],
                7 + coefficients * (np.sqrt(trailing) - np.sqrt(leading)))
            fit_info.add_uniform_fit_param("sector1.fraction", 0, 1)
            with self.assertRaises(ValueError):
                retriever._validate_params(fit_info, self.calculator)

    def test_time_shift_fraction_response(self):
        from platon.combined_retriever import CombinedRetriever
        retriever = CombinedRetriever()
        model = TwoSectorTerminator(
            TerminatorSector(isothermal(900), 1e3), TerminatorSector(isothermal(1400), 1e6))
        _, depths, info = self.calculator.compute_depths(model, self.Rs, self.Mp, self.Rp)
        coefficients = np.full(len(depths), 3e3)
        grid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        g = np.array([0.29, 0.79, 1.0, 0.79, 0.29])
        common = dict(transit_terminator=model, time_shifts=np.zeros(len(depths)),
                      time_shift_errors=np.ones(len(depths)), a=A_ORBIT,
                      time_shift_coefficients=coefficients)
        plain = retriever.get_default_fit_info(self.Rs, self.Mp, self.Rp, **common)
        scaled = retriever.get_default_fit_info(self.Rs, self.Mp, self.Rp,
                                                time_shift_fraction_response=(grid, g), **common)
        for fit_info in (plain, scaled):
            for name in ("sector1.T", "sector2.T"):
                fit_info.add_uniform_fit_param(name, 500, 2000)
        args = (self.calculator, None)
        rest = (depths, np.full_like(depths, 1e-5), None, None)
        params = [plain._get(n) for n in plain.fit_param_names]
        # At f = 1/2 (g = 1) the response leaves the model exactly unchanged
        a = retriever._ln_like(params, *args, plain, *rest, ret_best_fit=True)[1]
        b = retriever._ln_like(params, *args, scaled, *rest, ret_best_fit=True)[1]
        np.testing.assert_array_equal(a["time_shifts"], b["time_shifts"])
        # A free fraction: shifts scale by g(f), depths are combined by fraction
        scaled.add_uniform_fit_param("sector1.fraction", 0.1, 0.9)
        retriever._validate_params(scaled, self.calculator)
        params = [scaled._get(n) for n in scaled.fit_param_names]
        params[scaled.fit_param_names.index("sector1.fraction")] = 0.3
        best = retriever._ln_like(params, *args, scaled, *rest, ret_best_fit=True)
        leading, trailing = best[1]["cold_depths"], best[1]["hot_depths"]
        np.testing.assert_allclose(best[1]["time_shifts"],
                                   0.79 * coefficients * (np.sqrt(trailing) - np.sqrt(leading)))
        np.testing.assert_allclose(best[0], 0.3 * leading + 0.7 * trailing)
        # Without the response, or with a prior beyond its grid, a free fraction is refused
        plain.add_uniform_fit_param("sector1.fraction", 0.1, 0.9)
        with self.assertRaises(ValueError):
            retriever._validate_params(plain, self.calculator)
        scaled.all_params["sector1.fraction"].low_lim = 0.05
        with self.assertRaises(ValueError):
            retriever._validate_params(scaled, self.calculator)

    def test_time_shift_depths_per_visit(self):
        model = TwoSectorTerminator(TerminatorSector(isothermal(900)),
                                    TerminatorSector(isothermal(1400)))
        args = (model, self.Rs, self.Mp, self.Rp)
        _, first, first_info = self.calculator.compute_depths(
            *args, T_star=5000, T_het=4000, het_cov_frac=0.1)
        _, second, second_info = self.calculator.compute_depths(
            *args, T_star=5000, T_het=4000, het_cov_frac=0.2)
        for full_output in (False, True):
            _, depths, info = self.calculator.compute_depths(
                *args, T_star=5000, T_het=4000, het_cov_frac=[0.2, 0.1, 0.2],
                full_output=full_output)
            np.testing.assert_allclose(depths, [second[0], first[1], second[2]])
            for name in ("cold_depths", "hot_depths"):
                np.testing.assert_allclose(info[name], [second_info[name][0],
                                           first_info[name][1], second_info[name][2]])

    def test_time_shifts_with_unocculted_heterogeneities(self):
        """Unocculted heterogeneities scale the whole light curve, and a symmetric
        fit's timing sensitivity with it, so time shifts follow the limb depths
        without them (same T_star), while the transit depths keep the correction."""
        from platon.combined_retriever import CombinedRetriever
        retriever = CombinedRetriever()
        model = TwoSectorTerminator(
            TerminatorSector(isothermal(900), 1e3), TerminatorSector(isothermal(1400), 1e6))
        args = (model, self.Rs, self.Mp, self.Rp)
        _, _, plain = self.calculator.compute_depths(*args, T_star=5000)
        coefficients = np.array([2.8e3, 2.9e3, 3e3])
        expected = coefficients * (np.sqrt(plain["hot_depths"]) - np.sqrt(plain["cold_depths"]))
        visits = {"v1": (0, 1), "v2": (1, 3)}
        cases = {
            "T_het = T_star": (dict(T_het=5000, het_cov_frac=0.2), {}),
            "spot": (dict(T_het=4000, het_cov_frac=0.2), {}),
            "spot and facula": (dict(T_het=4000, het_cov_frac=0.2, T_het2=5600, het2_cov_frac=0.1), {}),
            "per visit": (dict(transit_visits=visits), {"v1.T_het": 4000, "v1.het_cov_frac": 0.2,
                                                         "v2.T_het": 4300, "v2.het_cov_frac": 0.1})}
        for label, (kwargs, visit_values) in cases.items():
            fit_info = retriever.get_default_fit_info(
                self.Rs, self.Mp, self.Rp, T_star=5000, transit_terminator=model,
                time_shifts=np.zeros(3), time_shift_errors=np.ones(3), a=A_ORBIT,
                time_shift_coefficients=coefficients, **kwargs)
            for name, value in visit_values.items():
                fit_info.all_params[name].best_guess = value
            for name in ("sector1.T", "sector2.T"):
                fit_info.add_uniform_fit_param(name, 500, 2000)
            params = [fit_info._get(name) for name in fit_info.fit_param_names]
            depths, info, _, _, _ = retriever._ln_like(
                params, self.calculator, None, fit_info, np.full(3, 0.01), np.full(3, 1e-4),
                None, None, ret_best_fit=True)
            hets = CombinedRetriever._visit_hets(fit_info._interpret_param_array(params), 3)
            _, corrected, _ = self.calculator.compute_depths(*args, T_star=5000, **hets)
            np.testing.assert_allclose(depths, corrected, err_msg=label)
            np.testing.assert_allclose(info["time_shifts"], expected, rtol=1e-4, err_msg=label)
            # The shifts of the corrected limb depths are sqrt(eps) too large
            old = coefficients * (np.sqrt(info["hot_depths"]) - np.sqrt(info["cold_depths"]))
            if label == "T_het = T_star":
                np.testing.assert_allclose(old, expected, rtol=1e-4)
            else:
                self.assertTrue(np.all(np.abs(old / expected - 1) > 1e-3), label)

    def test_guillot_retrieval_likelihood(self):
        try:
            from platon.combined_retriever import CombinedRetriever
        except ModuleNotFoundError as error:
            self.skipTest(str(error))

        model = TwoSectorTerminator(
            TerminatorSector(guillot(0.9, -1.2), 1e3),
            TerminatorSector(guillot(1.25, -0.6), 1e6), 0.5)
        _, depths, _ = self.calculator.compute_depths(
            model, self.Rs, self.Mp, self.Rp)
        errors = np.full_like(depths, 1e-5)
        retriever = CombinedRetriever()

        # The star and orbit come from the template; T_star and a are not
        # passed here
        fit_info = retriever.get_default_fit_info(
            self.Rs, self.Mp, self.Rp, T=None, transit_terminator=model)
        self.assertEqual(fit_info._get("T_star"), T_STAR)
        self.assertEqual(fit_info._get("a"), A_ORBIT)
        fit_info.add_uniform_fit_param("sector1.beta", 0.5, 1.5)
        fit_info.add_uniform_fit_param("sector2.beta", 0.5, 1.5)
        fit_info.add_uniform_fit_param("sector1.log_gamma", -3, 1)
        retriever._validate_params(fit_info, self.calculator)
        params = np.array([
            fit_info.all_params[name].best_guess
            for name in fit_info.fit_param_names])
        log_likelihood = retriever._ln_like(
            params, self.calculator, None, fit_info,
            depths, errors, None, None)
        self.assertTrue(np.isfinite(log_likelihood))

        with self.assertRaises(ValueError):
            retriever.get_default_fit_info(
                0.9 * self.Rs, self.Mp, self.Rp, T=None,
                transit_terminator=model)


if __name__ == "__main__":
    unittest.main()
