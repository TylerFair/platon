import numpy as np
from scipy.special import expn

from .constants import G
from .params import NUM_LAYERS, MIN_P, MAX_P


# Set only inside Profile.resampled: the grid the class-method constructors
# evaluate on, instead of the default one
_GRID_OVERRIDE = None


def layer_pressures(num_layers=None, min_pressure=None):
    """num_layers (default NUM_LAYERS) log-uniform pressures from min_pressure
    (default MIN_P) to MAX_P, in Pa; with both defaults, the default grid."""
    return np.logspace(np.log10(MIN_P if min_pressure is None else min_pressure),
                       np.log10(MAX_P),
                       NUM_LAYERS if num_layers is None else int(num_layers))


def _default_pressures():
    if _GRID_OVERRIDE is not None:
        return np.array(_GRID_OVERRIDE, dtype=np.float64)
    return layer_pressures()


# Two-point profile: T_top at and above MIN_P (1e-4 Pa = 1e-9 bar, the default grid's top; isothermal above it on
# grids that extend higher), T_bottom at and below 1 bar (1e5 Pa), linear in log10 P between
TWO_POINT_LOG_P_TOP = np.log10(MIN_P)
TWO_POINT_LOG_P_BOTTOM = 5.0


def two_point_temperatures(pressures, T_top, T_bottom):
    """T_bottom at and below P_bottom (1 bar), T_top at and above P_top (MIN_P = 1e-4 Pa), linear in log10 P between.  Broadcasts over leading
    axes of T_top / T_bottom (one shared expression for the scalar and batched paths)."""
    f = np.clip((TWO_POINT_LOG_P_BOTTOM - np.log10(pressures)) / (TWO_POINT_LOG_P_BOTTOM - TWO_POINT_LOG_P_TOP), 0.0, 1.0)
    T_top = np.asarray(T_top, dtype=np.float64)[..., None]
    T_bottom = np.asarray(T_bottom, dtype=np.float64)[..., None]
    return T_bottom + (T_top - T_bottom) * f


class Profile:
    """A temperature/pressure profile.

    Create one with Profile(pressures, temperatures) to use arbitrary arrays
    directly, or with one of the class-method constructors, which compute
    the temperatures on the default pressure grid::

        Profile.isothermal(1000)
        Profile.two_point(T_top, T_bottom)
        Profile.parametric(T0, P1, alpha1, alpha2, P3, T3)
        Profile.guillot(T_star, Rs, a, Mp, Rp, beta, log_k_th, log_gamma)
        Profile.radiative_solution(T_star, Rs, a, Mp, Rp, beta, ...)
        Profile.from_arrays(P_profile, T_profile)
        Profile.from_params_dict(profile_type, params_dict)

    T/P profiles are computed on the host in numpy (float64); they are tiny
    arrays, and several profile types need scipy.special.expn."""

    def __init__(self, pressures, temperatures):
        """Profile with the given temperatures (K) at the given pressures
        (Pa), used as-is with no interpolation."""
        self.pressures = np.asarray(pressures, dtype=np.float64)
        self.temperatures = np.asarray(temperatures, dtype=np.float64)
        if self.pressures.shape != self.temperatures.shape:
            raise ValueError(
                "pressures and temperatures must have the same shape")
        self.profile_type = None
        self.profile_params = {}

    @classmethod
    def _parameterized(cls, temperatures, profile_type, profile_params):
        profile = cls(_default_pressures(), temperatures)
        profile.profile_type = profile_type
        profile.profile_params = profile_params
        return profile

    def resampled(self, pressures):
        """This profile on another pressure grid: the parameterized profiles
        are re-evaluated at the new pressures (their functions of P do not
        depend on the grid), and from_arrays profiles are re-interpolated
        from the arrays given, linearly in log P (constant beyond their
        ends).  Returns self on the same grid, and for
        Profile(pressures, temperatures), which is always used as given.

        Above the default grid's top (MIN_P = 1e-4 Pa) every family is
        isothermal, or (Guillot, radiative_solution) follows its own
        optically thin limit, which it has already reached there: a grid
        that extends higher only adds absorbing path at the top
        temperature.  isothermal and two_point are constant there by
        construction, parametric is held at its MIN_P temperature (its
        upper layer is anchored at P0 = MIN_P), and from_arrays is constant
        above the highest pressure point given."""
        pressures = np.asarray(pressures, dtype=np.float64)
        if self.profile_type is None or (
                pressures.shape == self.pressures.shape and
                np.array_equal(pressures, self.pressures)):
            return self
        params = dict(self.profile_params)
        builders = {
            "isothermal": lambda: Profile.isothermal(params["T"]),
            "parametric": lambda: Profile.parametric(**params),
            "guillot": lambda: Profile.guillot(**params),
            "radiative_solution": lambda: Profile.radiative_solution(**params),
            "two_point": lambda: Profile.two_point(**params)}
        if "P_profile" in params:
            builders["arrays"] = lambda: Profile.from_arrays(
                params["P_profile"], params["T_profile"])
        if self.profile_type in builders:
            global _GRID_OVERRIDE
            saved, _GRID_OVERRIDE = _GRID_OVERRIDE, pressures
            try:
                return builders[self.profile_type]()
            finally:
                _GRID_OVERRIDE = saved
        temperatures = np.interp(np.log10(pressures), np.log10(self.pressures),
                                 self.temperatures)
        profile = Profile(pressures, temperatures)
        profile.profile_type = "arrays"
        return profile

    def get_temperatures(self):
        return np.array(self.temperatures)

    def get_pressures(self):
        return np.array(self.pressures)

    @classmethod
    def from_params_dict(cls, profile_type, params_dict, suffix=""):
        """Creates the profile from parameters named in params_dict.  If
        suffix is given (e.g. "_transit"), parameters with the suffixed name
        (e.g. T0_transit) override the unsuffixed ones (e.g. T0), allowing
        separate profiles to coexist in one params_dict."""
        if suffix:
            params_dict = dict(params_dict)
            for name, value in list(params_dict.items()):
                if name.endswith(suffix) and value is not None:
                    params_dict[name[:-len(suffix)]] = value
        if profile_type == "isothermal":
            return cls.isothermal(params_dict["T"])
        elif profile_type == "parametric":
            return cls.parametric(
                params_dict["T0"], 10**params_dict["log_P1"],
                params_dict["alpha1"], params_dict["alpha2"],
                10**params_dict["log_P3"], params_dict["T3"])
        elif profile_type == "radiative_solution":
            return cls.radiative_solution(**params_dict)
        elif profile_type == "guillot":
            return cls.guillot(
                params_dict["T_star"], params_dict["Rs"], params_dict["a"],
                params_dict["Mp"], params_dict["Rp"], params_dict["beta"],
                params_dict["log_k_th"], params_dict["log_gamma"],
                params_dict.get("T_int", 100))
        elif profile_type == "two_point":
            return cls.two_point(params_dict["T_top"], params_dict["T_bottom"])
        else:
            raise ValueError("Unknown profile type: {}".format(profile_type))

    @classmethod
    def from_arrays(cls, P_profile, T_profile):
        """Interpolates the given profile (in log P; constant beyond its
        ends) onto the default pressure grid; a calculator on other layers
        re-interpolates it from these arrays.  To use the arrays as-is,
        call Profile(pressures, temperatures) instead."""
        P_profile = np.array(P_profile, dtype=np.float64)
        T_profile = np.array(T_profile, dtype=np.float64)
        temperatures = np.interp(np.log10(_default_pressures()),
                                 np.log10(P_profile), T_profile)
        return cls._parameterized(temperatures, "arrays", dict(
            P_profile=P_profile, T_profile=T_profile))

    @classmethod
    def two_point(cls, T_top, T_bottom):
        """T_top at and above MIN_P (1e-4 Pa = 1e-9 bar, the default grid's top), T_bottom at and below 1 bar, linear in
        log P between."""
        temperatures = two_point_temperatures(_default_pressures(), T_top, T_bottom)
        return cls._parameterized(temperatures, "two_point", dict(T_top=T_top, T_bottom=T_bottom))

    @classmethod
    def isothermal(cls, T_day):
        temperatures = np.ones(len(_default_pressures())) * T_day
        return cls._parameterized(temperatures, "isothermal", {"T": T_day})

    @classmethod
    def parametric(cls, T0, P1, alpha1, alpha2, P3, T3):
        '''Parametric model from https://arxiv.org/pdf/0910.1347.pdf

        Its upper layer is anchored at P0 = MIN_P (1e-4 Pa, the default
        grid's top), and the paper defines it only for P >= P0.  On grids
        that extend higher the profile is isothermal above P0, at its P0
        temperature (T0 when P1 > P0); continuing the upper layer instead
        would heat the gas by ln(P/P0)**2 / alpha1**2 (e.g. by 4772 K at
        1e-7 Pa for alpha1 = 0.1).'''
        P0 = np.min(layer_pressures())   # the default top, on any grid
        P = np.maximum(_default_pressures(), P0)

        ln_P2 = alpha2**2 * (T0 + np.log(P1 / P0)**2 / alpha1**2 - T3) - \
            np.log(P1)**2 + np.log(P3)**2
        ln_P2 /= 2 * np.log(P3 / P1)
        P2 = np.exp(ln_P2)
        T2 = T3 - np.log(P3 / P2)**2 / alpha2**2

        with np.errstate(divide="ignore", invalid="ignore"):
            temperatures = np.where(
                P < P1, T0 + np.log(P / P0)**2 / alpha1**2,
                np.where(P < P3, T2 + np.log(P / P2)**2 / alpha2**2, T3))
        return cls._parameterized(temperatures, "parametric", dict(
            T0=T0, P1=P1, alpha1=alpha1, alpha2=alpha2, P3=P3, T3=T3))

    @classmethod
    def guillot(cls, T_star, Rs, a, Mp, Rp, beta, log_k_th, log_gamma,
                T_int=100):
        """The one-visible-channel profile from Guillot (2010).  As in
        radiative_solution, the irradiation temperature is
        beta * T_star * sqrt(Rs / (2a)); this is radiative_solution with a
        single visible channel.  log_k_th is log10 of the thermal opacity in
        m^2/kg; all other inputs are SI."""
        temperatures = cls.radiative_solution(
            T_star, Rs, a, Mp, Rp, beta, log_k_th, log_gamma,
            T_int=T_int).temperatures
        return cls._parameterized(temperatures, "guillot", dict(
            T_star=T_star, Rs=Rs, a=a, Mp=Mp, Rp=Rp, beta=beta,
            log_k_th=log_k_th, log_gamma=log_gamma, T_int=T_int))

    @classmethod
    def radiative_solution(cls, T_star, Rs, a, Mp, Rp, beta,
                           log_k_th, log_gamma, log_gamma2=None,
                           alpha=0, T_int=100, **ignored_kwargs):
        '''From Line et al. 2013: http://adsabs.harvard.edu/abs/2013ApJ...775..137L, Equation 13 - 16.'''

        k_th = 10.0**log_k_th
        gamma = 10.0**log_gamma
        if log_gamma2 is None and alpha != 0:
            raise ValueError("log_gamma2 must be given when alpha != 0")
        gamma2 = 10.0**log_gamma2 if log_gamma2 is not None else None

        g = G * Mp / Rp**2
        T_eq = beta * np.sqrt(Rs / (2 * a)) * T_star
        taus = k_th * _default_pressures() / g

        def incoming_stream_contribution(gamma):
            return 3.0 / 4 * T_eq**4 * \
                (2.0 / 3 + 2.0 / 3 / gamma *
                 (1 + (gamma * taus / 2 - 1) * np.exp(-gamma * taus)) +
                 2.0 * gamma / 3 * (1 - taus**2 / 2) * expn(2, gamma * taus))

        e1 = incoming_stream_contribution(gamma)
        T4 = 3.0 / 4 * T_int**4 * (2.0 / 3 + taus) + (1 - alpha) * e1

        if gamma2 is not None:
            e2 = incoming_stream_contribution(gamma2)
            T4 += alpha * e2
        return cls._parameterized(T4 ** 0.25, "radiative_solution", dict(
            T_star=T_star, Rs=Rs, a=a, Mp=Mp, Rp=Rp, beta=beta,
            log_k_th=log_k_th, log_gamma=log_gamma,
            log_gamma2=log_gamma2, alpha=alpha, T_int=T_int))
