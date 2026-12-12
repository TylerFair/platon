"""Calibration of the timing response of a symmetric transit fit."""
import numpy as np

_ANGLE, _WEIGHT = np.polynomial.legendre.leggauss(48)


def _intensity(mu, law, c, d):
    """Specific intensity divided by the unobscured stellar flux (R_star=1)."""
    if law == "power2":
        return (1 - c + c*mu**d) / (np.pi*(1 - c*d/(d+2)))
    return (1 - c*(1-mu) - d*(1-mu)**2) / (np.pi*(1 - c/3 - d/6))


def _half_boundary(x, y, radius, law, c, d):
    """Derivative of blocked flux with respect to the leading radius.

    In velocity-aligned coordinates x points along the motion. Clip the
    leading semicircular arc to the stellar disk before angular quadrature.
    Negating x gives the trailing response by reflection.
    """
    distance = np.hypot(x, y)
    cosine = (distance**2 + radius**2 - 1) / (2*radius*np.maximum(distance, 1e-30))
    width = np.arccos(np.clip(cosine, -1, 1))
    center = np.arctan2(np.abs(y), -x)
    total = np.zeros_like(x)
    for origin in (center, center - 2*np.pi):
        lo = np.maximum(-np.pi/2, origin-width)
        hi = np.minimum(np.pi/2, origin+width)
        use = hi > lo
        half = (hi[use]-lo[use])/2
        angle = lo[use, None] + half[:, None]*(1+_ANGLE)
        mu2 = (1 - distance[use, None]**2 - radius**2 +
               2*distance[use, None]*radius*np.cos(angle-origin[use, None]))
        intensity = _intensity(np.sqrt(np.maximum(0, mu2)), law, c, d)
        total[use] += radius * half * (intensity @ _WEIGHT)
    return total


def calibrate_time_shifts(period, a_rs, rp_rs, limb_darkening, *, b=None, inc=None,
                          times=None, cadence=None, window=None, exposure=0.,
                          subsamples=7, law="quadratic", errors=None, fit_trend=False):
    """Seconds of fitted midpoint shift per unit trailing minus leading radius ratio.

    Circular orbit. Supply period in days, a/R_star, one Rp/R_star or one
    per bin, impact parameter b or inclination inc in degrees, and one pair
    of quadratic or power2 limb-darkening coefficients per wavelength bin.
    Supply retained mid-exposure times in seconds relative to conjunction,
    or cadence and a (start, stop) window in seconds, stop excluded.
    Exposure is in seconds. Optional flux errors have shape (times,) or
    (bins, times). A fitted trend adds constant and linear flux terms.

    At a spherical planet, integrate the two semicircle boundary responses
    to simulate the first-order asymmetric light curve. Fit the linearized
    batman model in radius and midpoint by weighted least squares. Hold
    geometry and limb darkening fixed. Install platon[timing] for batman.
    """
    try:
        import batman
    except ImportError as exc:
        raise ImportError("Install platon[timing] to calibrate time shifts") from exc

    if (b is None) == (inc is None):
        raise ValueError("Specify exactly one of b or inc")
    if inc is not None:
        if not 0 < inc < 180:
            raise ValueError("Inclination must be in degrees between 0 and 180")
        b = abs(a_rs*np.cos(np.deg2rad(inc)))
    coeff = np.atleast_2d(np.asarray(limb_darkening, float))
    if (law not in ("quadratic", "power2") or coeff.ndim != 2 or coeff.shape[1] != 2
            or not len(coeff) or not np.isfinite(coeff).all()):
        raise ValueError("Supply one finite quadratic or power2 coefficient pair per bin")
    radii = np.broadcast_to(np.asarray(rp_rs, float), (len(coeff),))
    if (not np.isfinite([period, a_rs, b, exposure]).all() or period <= 0 or
            not np.all((radii > 0) & (radii < 1)) or a_rs <= 1+radii.max()
            or not 0 <= b < 1+radii.min() or exposure < 0
            or not isinstance(subsamples, int) or subsamples < 1):
        raise ValueError("Invalid transit geometry or exposure")
    if times is None:
        if cadence is None or not cadence > 0 or window is None:
            raise ValueError("Provide times or a window and positive cadence")
        times = np.arange(*window, cadence)
    elif window is not None or cadence is not None:
        raise ValueError("Specify either times or a cadence and window")
    times = np.asarray(times, float)
    period_s = period*86400.
    if (times.ndim != 1 or not times.size or not np.isfinite(times).all()
            or np.max(np.abs(times)) + exposure/2 >= period_s/4):
        raise ValueError("Times must cover a single primary transit")
    sigma = np.broadcast_to(1. if errors is None else np.asarray(errors, float),
                            (len(coeff), len(times)))
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("Flux errors must be finite and positive")
    n = subsamples if exposure else 1
    t = (times[:, None] + exposure*((np.arange(n)+.5)/n-.5)).ravel()
    phase = 2*np.pi*t/period_s
    X, Y = a_rs*np.sin(phase), b*np.cos(phase)
    vx, vy = a_rs*np.cos(phase), -b*np.sin(phase)
    speed = np.hypot(vx, vy)
    x, y = (X*vx + Y*vy)/speed, (Y*vx - X*vy)/speed

    def average(flux):
        return flux.reshape(-1, n).mean(axis=1)

    p = batman.TransitParams()
    p.t0, p.per, p.a = 0., period_s, a_rs
    p.inc, p.ecc, p.w = np.rad2deg(np.arccos(b/a_rs)), 0., 90.
    p.limb_dark = law
    result = []
    for radius, (c, d), err in zip(radii, coeff, sigma):
        if ((law == "power2" and d <= 0) or
                np.min(_intensity(np.linspace(0, 1, 101), law, c, d)) < 0):
            raise ValueError("Unphysical limb darkening")
        p.u, p.rp, p.t0 = [c, d], radius, 0.
        model = batman.TransitModel(p, t, fac=.002 if law == "power2" else None)

        def symmetric(epoch, r):
            p.t0, p.rp = epoch, r
            return average(model.light_curve(p))

        # At fixed mean radius, dR_L/d(delta)=-1/2, dR_T/d(delta)=+1/2.
        # Flux decreases as the blocked area increases.
        signal = average((_half_boundary(x, y, radius, law, c, d)
                          - _half_boundary(-x, y, radius, law, c, d))/2)
        dt, dr = period_s/(2*np.pi*a_rs)*radius*1e-4, radius*1e-5
        columns = [(symmetric(dt, radius) - symmetric(-dt, radius))/(2*dt),
                   (symmetric(0, radius+dr) - symmetric(0, radius-dr))/(2*dr)]
        if fit_trend:
            columns.extend([np.ones_like(times), times])
        design = np.column_stack(columns)/err[:, None]
        norms = np.linalg.norm(design, axis=0)
        if np.any(norms == 0) or np.linalg.cond(design/norms) > 1e10:
            raise ValueError("Transit window does not constrain the fit")
        fit = np.linalg.lstsq(design/norms, signal/err, rcond=None)[0]/norms
        result.append(fit[0])
    return np.array(result)
