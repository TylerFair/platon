"""Transit layer quadrature (TransitDepthCalculator transit_quadrature).

Quadrature-only tests, ported from time_domain_v2's
tests/v2/test_v2_layer_quadrature.py and run in float64 on a continuous toy
atmosphere:

* the second-order tau weights reproduce scipy.quad integration of the same
  piecewise (node-interpolated) atmosphere;
* the depth matches a dense, independent integration of that atmosphere, with
  an observed order >= 1.8 (the first-order scheme: < 1.3);
* the weights reduce to the trapezoid rule without a cloud; the depth is
  continuous, with finite gradients, in the cloud-deck pressure.

PLATON-level tests (FP32 model, packaged opacities):

* the default is second order on 125 layers from 1e-7 Pa (2026-12-19);
* LEGACY_TRANSIT (first_order, profile's own layers) reproduces the transit
  core before the option bit for bit;
* the batched likelihood equals the scalar one with second_order on 80 layers;
* second_order depths are continuous in the deck pressure, first_order ones a
  staircase, and second_order at 100 layers is closer to 400 layers.
"""
import unittest

import numpy as np
import jax
import jax.numpy as jnp
from scipy import integrate

from platon import _forward_model as fm
from platon._forward_prep import prepare_forward_inputs
from platon.combined_retriever import CombinedRetriever
from platon.constants import M_jup, R_jup, R_sun
from platon.TP_profile import Profile, _default_pressures, layer_pressures
from platon.terminator import TerminatorSector, TwoSectorTerminator
from platon.transit_depth_calculator import (TransitDepthCalculator, DEFAULT_TRANSIT,
                                             LEGACY_TRANSIT)

kB, G, AMU = 1.380649e-23, 6.674e-11, 1.66054e-27
MP, RP, RS, MU = 0.28 * 1.898e27, 9.0e7, 6.9e8, 2.3


def toy(N, cloud=None, nlam=6, seed=1, p_range=(1e-7, 1e8)):
    """Continuous toy atmosphere at N log-uniform nodes, model hydrostatics."""
    P = np.logspace(np.log10(p_range[0]), np.log10(p_range[1]), N)
    lnP = np.log(P)
    T = 900.0 + 350.0 * np.tanh((lnP - np.log(1e3)) / 2.5) + 80 * np.sin(lnP / 1.7)
    seg = np.diff(lnP) * 0.5 * (T[1:] + T[:-1]) * kB / (G * MP * MU * AMU)
    C = np.concatenate([[0.0], np.cumsum(seg)])
    inv_r = 1.0 / RP + (C - np.interp(np.log(1e5), lnP, C))
    radii = 1.0 / inv_r
    n = P / (kB * T)
    rng = np.random.default_rng(seed)
    lnsig = rng.uniform(np.log(1e-30), np.log(1e-23), nlam)
    beta = rng.uniform(-3, 3, nlam)
    cia = rng.uniform(-1, 1, nlam)
    coeff = (np.exp(lnsig)[:, None] * (T / 1000.0)[None, :] ** beta[:, None] * n[None, :]
             + 10 ** cia[:, None] * 1e-50 * (n * n)[None, :] + 5e-31 * n[None, :])
    if cloud is None:
        floor, mask = N - 1, np.ones(N - 1)
    else:
        above = P < cloud
        floor = int(np.clip(above.sum() - 1, 0, N - 1))
        mask = above[1:].astype(float)
        k = min(floor, N - 2)
        if floor < N - 1:
            mask[k] = np.clip((np.log(cloud) - lnP[k]) / (lnP[k + 1] - lnP[k]), 0, 1)
    return radii, lnP, coeff, mask, floor


def r_floor_of(radii, mask, floor):
    n = radii.size
    below = min(floor, n - 2)
    frac = mask[below] if floor < n - 1 else 0.0
    return radii[floor] + frac * (radii[below + 1] - radii[below])


def kappa_interp(r, k, radii, lnP, kap, alpha):
    """Piecewise atmosphere inside shell k: kappa / P^alpha linear in u, ln P
    linear in 1/r (independent re-implementation)."""
    u = (1 / r - 1 / radii[k]) / (1 / radii[k + 1] - 1 / radii[k])
    lnp = lnP[k] + u * (lnP[k + 1] - lnP[k])
    q0 = kap[..., k] * np.exp(-alpha * lnP[k])
    q1 = kap[..., k + 1] * np.exp(-alpha * lnP[k + 1])
    return np.exp(alpha * lnp) * ((1 - u) * q0 + u * q1)


def tau_quad(b, radii, lnP, kap, alpha):
    """tau(b) = 2 int kappa r dr / sqrt(r^2-b^2) by scipy.quad, shell by shell."""
    tot = 0.0
    for k in range(radii.size - 1):
        lo, hi = radii[k + 1], radii[k]
        if hi <= b:
            break
        if lo <= b:   # tangent shell: integrable singularity at r = b
            def f(r):
                return 2 * kappa_interp(r, k, radii, lnP, kap, alpha) * r / np.sqrt(r + b)
            v, _ = integrate.quad(f, b, hi, weight="alg", wvar=(-0.5, 0.0), epsabs=0,
                                  epsrel=1e-12)
        else:
            def f(r):
                return 2 * kappa_interp(r, k, radii, lnP, kap, alpha) * r / np.sqrt(r * r - b * b)
            v, _ = integrate.quad(f, lo, hi, epsabs=0, epsrel=1e-12)
        tot += v
    return tot


def depth_dense(radii, lnP, kap, mask, floor, alpha, sub=24, ng=16):
    """Dense depth of the piecewise atmosphere: tau on `sub` sub-chords per shell,
    area by trapezoid on the sub-chords, from the cloud radius to the top."""
    x, g = np.polynomial.legendre.leggauss(ng)
    rc = r_floor_of(radii, mask, floor)
    N = radii.size
    bs = []
    for k in range(N - 1):
        if radii[k] <= rc:
            break
        lo = max(radii[k + 1], rc)
        bs.append(np.linspace(radii[k], lo, sub + 1)[:-1])
    bs = np.concatenate(bs + [[rc]])
    tau = np.zeros((kap.shape[0], bs.size))
    k = np.arange(N - 1)
    D = lnP[k + 1] - lnP[k]
    q0 = kap[:, k] * np.exp(-alpha * lnP[k])
    q1 = kap[:, k + 1] * np.exp(-alpha * lnP[k + 1])
    for i, b in enumerate(bs):
        n = int(np.sum(radii[:-1] > b))
        hi, lo = radii[:n], radii[1:n + 1]
        s_hi = np.sqrt(hi * hi - b * b)
        s_lo = np.sqrt(np.maximum(lo * lo - b * b, 0.0))
        s = s_lo[:, None] + 0.5 * (1 + x)[None, :] * (s_hi - s_lo)[:, None]
        r = np.sqrt(s * s + b * b)
        u = (1 / r - 1 / hi[:, None]) / (1 / lo[:, None] - 1 / hi[:, None])
        lnp = lnP[:n, None] + u * D[:n, None]
        kv = np.exp(alpha * lnp)[None] * ((1 - u)[None] * q0[:, :n, None] +
                                          u[None] * q1[:, :n, None])
        tau[:, i] = np.einsum("lnq,q,n->l", kv, g, s_hi - s_lo)
    A = -np.expm1(-tau)
    trapezoid = getattr(np, "trapezoid", None) or np.trapz
    area = -trapezoid(A * bs, bs, axis=1)   # bs descending
    return (rc / RS) ** 2 + 2 / RS ** 2 * area


SECOND = fm.ForwardConfig(*([None] * 15), transit_quadrature="second_order")
FIRST = SECOND._replace(transit_quadrature="first_order")


def model_depth(cfg, radii, lnP, coeff, mask, floor):
    radii, lnP = jnp.asarray(radii), jnp.asarray(lnP)
    dr = radii[:-1] - radii[1:]
    W = fm._transit_path_matrix(cfg, radii, dr, jnp.exp(lnP))
    r_floor, w = fm._transit_area(cfg, radii, dr, jnp.asarray(mask), floor)
    A = -jnp.expm1(-(jnp.asarray(coeff) @ W))
    return np.asarray((r_floor / RS) ** 2 + 2 / RS ** 2 * (A @ w))


def new_depth(*args):
    return model_depth(SECOND, *args)


def current_depth(radii, lnP, coeff, mask, floor):
    # first order with a binary mask (its own cloud convention)
    return model_depth(FIRST, radii, lnP, coeff, np.floor(mask), floor)


class TestQuadratureToy(unittest.TestCase):
    """float64, toy atmosphere."""

    def setUp(self):
        self._x64 = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)

    def tearDown(self):
        jax.config.update("jax_enable_x64", self._x64)

    def test_tau_weights_match_scipy_quad(self):
        radii, lnP, coeff, _, _ = toy(24, p_range=(1e-3, 1e6))
        kap = coeff[:2]
        dr = radii[:-1] - radii[1:]
        for alpha in (0.0, 1.0):
            W8 = np.asarray(fm._second_order_tau_weights(jnp.asarray(radii), jnp.asarray(dr),
                                                         jnp.asarray(lnP), alpha, 8))
            Wd = np.asarray(fm._second_order_tau_weights(jnp.asarray(radii), jnp.asarray(dr),
                                                         jnp.asarray(lnP), alpha))
            for j in (0, 1, 7, 15, 22):
                ref = np.array([tau_quad(radii[j + 1], radii, lnP, kap[i], alpha)
                                for i in range(2)])
                self.assertLess(np.max(np.abs(kap @ W8[:, j] / ref - 1)), 1e-9)
                self.assertLess(np.max(np.abs(kap @ Wd[:, j] / ref - 1)), 1e-4)

    def test_depth_matches_dense_piecewise_integration(self):
        for cloud in (None, 3.0e3):
            errs = []
            for N in (48, 96, 192):
                radii, lnP, coeff, mask, floor = toy(N, cloud=cloud, nlam=4, p_range=(1e-6, 1e6))
                d_ref = depth_dense(radii, lnP, coeff, mask, floor, fm.QUAD_ALPHA)
                e = np.max(np.abs(new_depth(radii, lnP, coeff, mask, floor) - d_ref))
                ec = np.max(np.abs(current_depth(radii, lnP, coeff, mask, floor) - d_ref))
                self.assertLess(e, 0.25 * ec)
                errs.append(e)
            self.assertGreater(min(np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])), 1.8)

    def test_order_of_convergence(self):
        Ns = (63, 125, 250)
        for cloud in (None, 2.0e3):
            ref = new_depth(*toy(2000, cloud=cloud))
            e_new = [np.max(np.abs(new_depth(*toy(N, cloud=cloud)) - ref)) for N in Ns]
            e_cur = [np.max(np.abs(current_depth(*toy(N, cloud=cloud)) - ref)) for N in Ns]
            p_new = -np.polyfit(np.log(Ns), np.log(e_new), 1)[0]
            p_cur = -np.polyfit(np.log(Ns), np.log(e_cur), 1)[0]
            self.assertGreaterEqual(p_new, 1.8)
            self.assertLess(p_cur, 1.3)

    def test_reduces_to_plain_trapezoid_without_cloud(self):
        radii, lnP, _, mask, floor = toy(30)
        dr = radii[:-1] - radii[1:]
        r_floor, w = fm._second_order_area(jnp.asarray(radii), jnp.asarray(dr),
                                           jnp.asarray(mask), floor)
        ref = 0.5 * radii[1:] * (dr + np.concatenate([dr[1:], [0.0]]))
        ref[0] = radii[1] * (2.0 / 3.0 * dr[0] + 0.5 * dr[1])   # top shell: 2/3
        np.testing.assert_allclose(np.asarray(w), ref, rtol=1e-12)
        self.assertEqual(float(r_floor), radii[-1])
        # constant opacity: tau weights sum to the chord length (any alpha)
        W = np.asarray(fm._second_order_tau_weights(jnp.asarray(radii), jnp.asarray(dr),
                                                    jnp.asarray(lnP), 0.0, 2))
        np.testing.assert_allclose(W.sum(0), 2 * np.sqrt(radii[0] ** 2 - radii[1:] ** 2),
                                   rtol=1e-10)

    def _deck_fn(self, N=40):
        radii, lnP, coeff, _, _ = toy(N, nlam=3, p_range=(1e-3, 1e6))
        P = np.exp(lnP)
        Wl = np.array([0.3, -1.0, 0.7])

        def f(log_cloud):
            cloud = 10.0 ** log_cloud
            above = jnp.asarray(P) < cloud
            floor = jnp.clip(jnp.sum(above) - 1, 0, N - 1)
            shell = above[1:].astype(jnp.float64)
            k = jnp.minimum(floor, N - 2)
            frac = jnp.clip((jnp.log(cloud) - jnp.log(P[k])) /
                            (jnp.log(P[k + 1]) - jnp.log(P[k])), 0, 1)
            shell = shell.at[k].set(jnp.where(floor < N - 1, frac, shell[k]))
            r = jnp.asarray(radii)
            dr = r[:-1] - r[1:]
            W = fm._second_order_tau_weights(r, dr, jnp.asarray(lnP))
            r_floor, w = fm._second_order_area(r, dr, shell, floor)
            d = (r_floor / RS) ** 2 + 2 / RS ** 2 * (-jnp.expm1(-(jnp.asarray(coeff) @ W)) @ w)
            return jnp.sum(Wl * d)
        return f, P

    def test_depth_continuous_in_cloud_pressure(self):
        f, P = self._deck_fn()
        for k in (10, 17, 25):
            x0 = np.log10(P[k])
            self.assertLess(abs(float(f(x0 + 1e-9)) - float(f(x0 - 1e-9))), 1e-12)

    def test_finite_gradients_at_cloud_deck(self):
        f, P = self._deck_fn()
        for lc in (np.log10(P[17]), 0.5 * (np.log10(P[17]) + np.log10(P[18])), 9.0):
            self.assertTrue(np.isfinite(float(jax.grad(f)(lc))))
        lc = 0.5 * (np.log10(P[17]) + np.log10(P[18]))
        h = 1e-5
        fd = (f(lc + h) - f(lc - h)) / (2 * h)
        self.assertLess(abs(float(jax.grad(f)(lc)) - float(fd)), 1e-6 * abs(float(fd)) + 1e-12)


def _legacy_transit_core(cfg, data, pin):
    """The transit core before the transit_quadrature option (time_shift
    a0e7a99), verbatim."""
    inp = fm.unpack_inputs(cfg, pin)
    sc = inp.scalars
    atm = fm._compute_atmosphere(cfg, data, inp)
    Rs = sc[fm.SC_RS]
    dl = fm._get_dl(atm.radii)
    pad = jnp.zeros((1, dl.shape[1]), dtype=dl.dtype)
    dl_mid = 0.5 * (jnp.concatenate([dl, pad]) + jnp.concatenate([pad, dl]))
    if atm.perm is not None:
        dl_mid = dl_mid[atm.perm]
    tau_los = atm.coeff_perm @ dl_mid
    absorption_fraction = -jnp.expm1(-tau_los)
    shell_w = inp.shell_mask * atm.radii[1:] * atm.dr
    r_floor = atm.radii[inp.ints[fm.IX_FLOOR]]
    depths = (r_floor / Rs) ** 2 + 2.0 / Rs ** 2 * (absorption_fraction @ shell_w)
    stellar, corr = fm._stellar_spectrum(cfg, data, sc)
    if data.bin_idx is not None:
        binned = fm._bin_average(depths * corr, stellar, data)
    else:
        binned = depths * corr
    return fm.TransitOutputs(binned, depths, stellar, corr, tau_los,
                             absorption_fraction, atm)


def _legacy_depths_only(cfg, data, pin):
    """_transit_depths_only on the legacy core, verbatim."""
    out = _legacy_transit_core(cfg, data, pin)
    flag = jnp.where(out.atm.unbound, 1.0, 0.0)
    flag = jax.lax.optimization_barrier(flag)
    return jnp.concatenate([out.binned_depths, flag[None], out.atm.anchor[:1]])


PLANET = dict(star_radius=0.9 * R_sun, planet_mass=0.5 * M_jup, planet_radius=1.1 * R_jup)
GUILLOT = dict(T_star=5500, Rs=0.9 * R_sun, a=7.5e9, Mp=0.5 * M_jup, Rp=1.1 * R_jup,
               beta=1.0, log_k_th=-2.5, log_gamma=-0.5, T_int=200)


class TestTransitQuadrature(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bins = np.array([[lo, lo + 0.05e-6] for lo in np.arange(2.8e-6, 5.1e-6, 0.05e-6)])
        cls.calcs = {}

    def calc(self, transit_quadrature=None, num_layers=None, min_pressure=None):
        """The default calculator (transit_quadrature None), or the given options."""
        key = (transit_quadrature, num_layers, min_pressure)
        if key not in self.calcs:
            kw = {} if transit_quadrature is None else dict(
                transit_quadrature=transit_quadrature, num_layers=num_layers,
                min_pressure=min_pressure)
            c = TransitDepthCalculator(include_opacities=["H2O", "CO", "CO2", "CH4"], **kw)
            c.change_wavelength_bins(self.bins)
            self.calcs[key] = c
        return self.calcs[key]

    def depths(self, calc, cloudtop=np.inf, cloud_fraction=1, **kwargs):
        return calc.compute_depths(Profile.guillot(**GUILLOT), **PLANET, logZ=1, CO_ratio=0.5,
                                   cloudtop_pressure=cloudtop, cloud_fraction=cloud_fraction,
                                   **kwargs)[1]

    def test_default_is_second_order_125_layers_from_1e7(self):
        default = self.calc()
        self.assertEqual(DEFAULT_TRANSIT, dict(transit_quadrature="second_order",
                                               num_layers=125, min_pressure=1e-7))
        self.assertEqual(default.transit_quadrature, "second_order")
        np.testing.assert_array_equal(default.layer_pressures(), layer_pressures(125, 1e-7))
        for name, value in DEFAULT_TRANSIT.items():
            self.assertEqual(getattr(CombinedRetriever, name), value)
        # the default equals the explicit options, bit for bit
        np.testing.assert_array_equal(self.depths(default, 2e3),
                                      self.depths(self.calc("second_order", 125, 1e-7), 2e3))

    def test_legacy_flag_reproduces_old_transit_exactly(self):
        """TransitDepthCalculator(**LEGACY_TRANSIT): the transit before 2026-12-19."""
        legacy = jax.jit(_legacy_transit_core, static_argnums=0)
        legacy_only = jax.jit(_legacy_depths_only, static_argnums=0)
        self.assertEqual(LEGACY_TRANSIT, dict(transit_quadrature="first_order",
                                              num_layers=None, min_pressure=None))
        flagged = self.calc(**LEGACY_TRANSIT)
        self.assertEqual(flagged.transit_quadrature, "first_order")
        self.assertIsNone(flagged.layer_pressures())
        for cloudtop in (1e3, 1.3e3, np.inf):
            for c in (flagged,):
                cfg, inputs, _ = prepare_forward_inputs(
                    c.atm, **PLANET, P_profile=_default_pressures(),
                    T_profile=Profile.guillot(**GUILLOT).temperatures, logZ=1, CO_ratio=0.5,
                    CH4_mult=1, gases=None, vmrs=None, add_gas_absorption=True,
                    add_H_minus_absorption=False, add_scattering=True, scattering_factor=10,
                    scattering_slope=6, scattering_ref_wavelength=1e-6,
                    add_collisional_absorption=True, cloudtop_pressure=cloudtop,
                    custom_abundances=None, T_star=5500, T_het=None, het_cov_frac=None, ri=None,
                    frac_scale_height=1, number_density=0, part_size=1e-6, part_size_std=0.5,
                    P_quench=1e-99, zero_opacities=(), stellar_blackbody=False,
                    bot_pressure=cloudtop, transit_quadrature=c.transit_quadrature)
                data = c.atm.device_data()
                np.testing.assert_array_equal(
                    np.asarray(fm.transit_core(cfg, data, inputs).binned_depths),
                    np.asarray(legacy(cfg, data, inputs).binned_depths))
                raw = np.asarray(fm.transit_depths_core(cfg, data, inputs))
                np.testing.assert_array_equal(raw, np.asarray(legacy_only(cfg, data, inputs)))
                expected, _ = fm.split_transit_result(raw)
                np.testing.assert_array_equal(
                    self.depths(c, cloudtop, scattering_factor=10, scattering_slope=6,
                                T_star=5500), expected, err_msg=f"{c.transit_quadrature} {cloudtop}")

    def test_resampled_profile_is_reevaluated(self):
        grid = layer_pressures(80, 1e-7)
        self.assertEqual(len(grid), 80)
        self.assertEqual(grid[0], 1e-7)
        self.assertEqual(grid[-1], 1e8)
        np.testing.assert_array_equal(layer_pressures(), _default_pressures())
        prof = Profile.guillot(**GUILLOT)
        self.assertIs(prof.resampled(_default_pressures()), prof)
        coarse = prof.resampled(grid)
        np.testing.assert_array_equal(coarse.pressures, grid)
        # same function of pressure: the default-grid values reappear
        fine = prof.resampled(np.concatenate([grid[:1], _default_pressures()]))
        np.testing.assert_allclose(fine.temperatures[1:], prof.temperatures, rtol=1e-14)
        self.assertEqual(len(Profile.isothermal(900).resampled(grid).temperatures), 80)
        raw = Profile(_default_pressures(), prof.temperatures)   # explicit arrays: used as given
        self.assertIs(raw.resampled(grid), raw)
        arrays = Profile.from_arrays(_default_pressures(), prof.temperatures).resampled(grid)
        np.testing.assert_allclose(arrays.temperatures, np.interp(
            np.log10(grid), np.log10(_default_pressures()), prof.temperatures))
        par = Profile.parametric(1000, 1e2, 0.3, 0.4, 1e6, 1500)
        np.testing.assert_allclose(
            par.resampled(np.concatenate([grid[:1], _default_pressures()])).temperatures[1:],
            par.temperatures, rtol=1e-12)

    def test_staircase_removed(self):
        """first_order is constant between nodes in the deck pressure;
        second_order is monotonic and continuous across a node."""
        node = _default_pressures()[66]
        logs = np.log10(node) + np.array([-0.05, -0.02, -1e-4, 1e-4, 0.02, 0.05])
        first = np.array([self.depths(self.calc("first_order"), 10 ** x) for x in logs])
        second = np.array([self.depths(self.calc("second_order"), 10 ** x) for x in logs])
        np.testing.assert_array_equal(first[0], first[2])
        np.testing.assert_array_equal(first[3], first[5])
        self.assertGreater(np.max(np.abs(first[3] - first[2])), 1e-7)
        jump = np.max(np.abs(second[3] - second[2]))
        self.assertLess(jump, 0.02 * np.max(np.abs(first[3] - first[2])))
        means = second.mean(axis=1)   # a deeper deck blocks less
        self.assertTrue(np.all(np.diff(means) <= 0) and means[0] > means[-1])

    def test_second_order_converges_faster(self):
        ref = self.depths(self.calc("second_order", 400))
        e_first = np.max(np.abs(self.depths(self.calc("first_order")) - ref))
        e_second = np.max(np.abs(self.depths(self.calc("second_order")) - ref))
        e_second80 = np.max(np.abs(self.depths(self.calc("second_order", 80)) - ref))
        e_first400 = np.max(np.abs(self.depths(self.calc("first_order", 400)) - ref))
        self.assertLess(e_second, 0.1 * e_first)
        self.assertLess(e_second80, 0.1 * e_first)
        self.assertLess(e_second80, e_first400)

    def test_patchy_second_order_matches_two_terminators(self):
        c = self.calc("second_order", 80)
        cloudy = self.depths(c, 2e3)
        clear = self.depths(c, np.inf)
        np.testing.assert_allclose(self.depths(c, 2e3, cloud_fraction=0.3),
                                   0.3 * cloudy + 0.7 * clear, rtol=2e-6)

    def test_batched_matches_scalar_second_order(self):
        low, high, depths, errors = np.loadtxt(
            "tests/testing_data/hd209458b_transit_depths", unpack=True)
        bins = np.array([low, high]).T
        calc = TransitDepthCalculator(transit_quadrature="second_order", num_layers=80,
                                      min_pressure=1e-7)
        calc.change_wavelength_bins(bins)
        retriever = CombinedRetriever()
        rng = np.random.default_rng(5)
        Rs, a = 1.19 * R_sun, 7e9
        shared = dict(T_star=6000, Rs=Rs, a=a, Mp=0.73 * M_jup, Rp=1.4 * R_jup,
                      log_k_th=-2, T_int=100)
        for patchy in (False, True):
            sectors = [TerminatorSector(Profile.guillot(**shared, beta=beta, log_gamma=-1),
                                        cloudtop_pressure=1e5,
                                        cloud_fraction=.5 if patchy else 1)
                       for beta in (.7, .9)]
            full = CombinedRetriever.get_default_fit_info(
                Rs=Rs, Mp=0.73 * M_jup, Rp=1.4 * R_jup, T_star=6000, logZ=1, CO_ratio=.5,
                transit_terminator=TwoSectorTerminator(*sectors), a=a)
            priors = {"beta": (.6, 1.), "log_gamma": (-1.5, 0), "log_cloudtop_P": (0, 6),
                      "log_scatt_factor": (0, 2), "scatt_slope": (2, 6)}
            if patchy:
                priors["cloud_fraction"] = (0, 1)
            for sector in ("sector1.", "sector2."):
                for name, bounds in priors.items():
                    full.add_uniform_fit_param(sector + name, *bounds)
            for name, bounds in (("Rp", (1.3 * R_jup, 1.5 * R_jup)), ("logZ", (-1, 2)),
                                 ("CO_ratio", (.2, 1))):
                full.add_uniform_fit_param(name, *bounds)
            fit = CombinedRetriever._marginalize(full)
            batch = retriever._batched_ln_like(calc, None, fit, depths, errors, None, None,
                                               batch_size=8)
            self.assertIsNotNone(batch)
            self.assertEqual(len(batch.pressures), 80)
            self.assertEqual(batch.cfg.transit_quadrature, "second_order")
            rows = np.array([fit._from_unit_interval_array(u) for u in
                             rng.uniform(.02, .98, (12, len(fit.fit_param_names)))])
            expected = np.array([retriever._ln_like(row, calc, None, fit, depths, errors,
                                                    None, None) for row in rows])
            self.assertGreater(np.isfinite(expected).sum(), 6)
            np.testing.assert_array_equal(batch(rows), expected)


if __name__ == "__main__":
    unittest.main()
