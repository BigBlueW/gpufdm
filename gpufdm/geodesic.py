"""GeographicLib's Geodesic::Inverse (the version JSBSim 1.3.1 ships, src/GeographicLib/Geodesic.cpp, order-6 series,
double precision), batched in torch float64: the distance and the two azimuths of the shortest path between two
points on the ellipsoid.

    g = Geodesic(a, f)                           # a = equatorial radius, f = flattening (JSBSim: f = 1 - b/a)
    s12, azi1, azi2 = g.inverse(lat1, lon1, lat2, lon2)      # degrees in, metres-of-a out; azimuths in degrees

JSBSim uses it in FGLocation::GetDistanceTo / GetHeadingTo (position/distance-from-start-*, the waypoint FCS component).
Only Inverse (distance + azimuth, no area, no reduced length output) is ported: GenInverse, Lengths, Astroid,
InverseStart, Lambda12, A3f/C3f, A1m1f/C1f, A2m1f/C2f and Math::{sum, AngRound, AngDiff, sincosd, atan2d, norm, polyval}.
Not ported: Direct, GeodesicLine, area (C4), prolate ellipsoids (f < 0: InverseStart's other branch).

Every operation follows the C++ order so the result is bit for bit the one JSBSim computes wherever libm agrees
(tests/test_geodesic.py checks against JSBSim's own Geodesic.cpp). Each of the C++ branches is computed for every row
and selected with torch.where; the Newton iteration of GenInverse runs until no row is left (host sync once per
iteration) or, with iters=N, exactly N iterations (CUDA graphs: no sync; self.unfinished tells which rows ran out).

libm: sin, cos, atan2, sqrt as torch's (tests patch them with glibc's). hypot is torch.hypot (glibc's is not plain
IEEE operations: it picks an FMA kernel at run time, so the tests patch it with the real one). cbrt is glibc's
algorithm re-implemented in torch operations (bit-identical to glibc 2.39 on 2e6 samples; torch has no cbrt).
"""
import math

import torch

from gpufdm import jsbmath as JM
from gpufdm import probe

_A1M1 = [
    (1, 4, 64, 0, 256),  # (1-eps)*A1-1, polynomial in eps2 of order 3
]
_C1 = [
    (-1, 6, -16, 32),  # C1[1]/eps^1, polynomial in eps2 of order 2
    (-9, 64, -128, 2048),  # C1[2]/eps^2, polynomial in eps2 of order 2
    (9, -16, 768),  # C1[3]/eps^3, polynomial in eps2 of order 1
    (3, -5, 512),  # C1[4]/eps^4, polynomial in eps2 of order 1
    (-7, 1280),  # C1[5]/eps^5, polynomial in eps2 of order 0
    (-7, 2048),  # C1[6]/eps^6, polynomial in eps2 of order 0
]
_A2M1 = [
    (-11, -28, -192, 0, 256),  # (eps+1)*A2-1, polynomial in eps2 of order 3
]
_C2 = [
    (1, 2, 16, 32),  # C2[1]/eps^1, polynomial in eps2 of order 2
    (35, 64, 384, 2048),  # C2[2]/eps^2, polynomial in eps2 of order 2
    (15, 80, 768),  # C2[3]/eps^3, polynomial in eps2 of order 1
    (7, 35, 512),  # C2[4]/eps^4, polynomial in eps2 of order 1
    (63, 1280),  # C2[5]/eps^5, polynomial in eps2 of order 0
    (77, 2048),  # C2[6]/eps^6, polynomial in eps2 of order 0
]
_A3 = [
    (-3, 128),  # A3, coeff of eps^5, polynomial in n of order 0
    (-2, -3, 64),  # A3, coeff of eps^4, polynomial in n of order 1
    (-1, -3, -1, 16),  # A3, coeff of eps^3, polynomial in n of order 2
    (3, -1, -2, 8),  # A3, coeff of eps^2, polynomial in n of order 2
    (1, -1, 2),  # A3, coeff of eps^1, polynomial in n of order 1
    (1, 1),  # A3, coeff of eps^0, polynomial in n of order 0
]
_C3 = [
    (3, 128),  # C3[1], coeff of eps^5, polynomial in n of order 0
    (2, 5, 128),  # C3[1], coeff of eps^4, polynomial in n of order 1
    (-1, 3, 3, 64),  # C3[1], coeff of eps^3, polynomial in n of order 2
    (-1, 0, 1, 8),  # C3[1], coeff of eps^2, polynomial in n of order 2
    (-1, 1, 4),  # C3[1], coeff of eps^1, polynomial in n of order 1
    (5, 256),  # C3[2], coeff of eps^5, polynomial in n of order 0
    (1, 3, 128),  # C3[2], coeff of eps^4, polynomial in n of order 1
    (-3, -2, 3, 64),  # C3[2], coeff of eps^3, polynomial in n of order 2
    (1, -3, 2, 32),  # C3[2], coeff of eps^2, polynomial in n of order 2
    (7, 512),  # C3[3], coeff of eps^5, polynomial in n of order 0
    (-10, 9, 384),  # C3[3], coeff of eps^4, polynomial in n of order 1
    (5, -9, 5, 192),  # C3[3], coeff of eps^3, polynomial in n of order 2
    (7, 512),  # C3[4], coeff of eps^5, polynomial in n of order 0
    (-14, 7, 512),  # C3[4], coeff of eps^4, polynomial in n of order 1
    (21, 2560),  # C3[5], coeff of eps^5, polynomial in n of order 0
]

W = torch.where
PI = math.atan2(0.0, -1.0)
DEGREE = PI / 180
NORDER = 6
MAXIT1 = 20
GRAPH_ITERS = 20          # Newton iterations when a CUDA graph is being captured (no host sync possible): enough for
                          # every one of 120000 adversarial pairs (near-antipodal ones included) on JSBSim's earth
_DBL_MIN = 2.2250738585072014e-308


def _polyval(coeffs, x):
    """Math::polyval: Horner over the given coefficients (Python floats or tensors)."""
    y = coeffs[0]
    for p in coeffs[1:]:
        y = y * x + p
    return y


def _max0(x):
    """std::max(real(0), x) == (0 < x) ? x : 0."""
    return W(x > 0, x, torch.zeros_like(x))


def _hypot(x, y):
    return torch.hypot(x, y)


_CBRT_FACTOR = {}


def _cbrt(x):
    """glibc's cbrt (sysdeps/ieee754/dbl-64/s_cbrt.c) in torch operations: x = xm * 2^xe, xm in [0.5, 1), a degree-6
    polynomial start, one Halley step, scaled by 2^(xe % 3 / 3) and 2^(xe / 3)."""
    xm, xe = torch.frexp(x.abs())
    xm = xm.to(x.dtype)
    u = (0.354895765043919860
         + ((1.50819193781584896
             + ((-2.11499494167371287
                 + ((2.44693122563534430
                     + ((-1.83469277483613086
                         + (0.784932344976639262 - 0.145263899385486377 * xm) * xm)
                        * xm))
                    * xm))
                * xm))
            * xm))
    t2 = u * u * u
    xe = xe.to(torch.int64)
    factor = _CBRT_FACTOR.get(x.device)             # (built on the first call, outside any CUDA graph capture)
    if factor is None:
        factor = _CBRT_FACTOR[x.device] = torch.tensor(
            [1.0 / 1.5874010519681994748, 1.0 / 1.2599210498948731648, 1.0, 1.2599210498948731648,
             1.5874010519681994748], dtype=torch.float64, device=x.device)
    ym = u * (t2 + 2.0 * xm) / (2.0 * t2 + xm) * factor[2 + torch.fmod(xe, 3)]
    ym = W(x > 0.0, ym, -ym)
    return W(x == 0.0, x, torch.ldexp(ym, torch.div(xe, 3, rounding_mode="trunc")))


def _remquo(x, y):
    """std::remquo(x, y) for a Python scalar y > 0: IEEE remainder (|r| <= y/2, ties to the even quotient) and the
    quotient. fmod is exact, so every step here is."""
    r = torch.fmod(x, y)
    q = JM.div(x - r, y)                                 # exact integer
    half = y / 2
    over = (r.abs() > half) | ((r.abs() == half) & (torch.fmod(q, 2.0) != 0))
    step = W(r < 0, torch.full_like(r, -y), torch.full_like(r, y))
    r = W(over, r - step, r)
    q = W(over, W(step > 0, q + 1.0, q - 1.0), q)
    return r, q


def _sum(u, v):
    """Math::sum: error-free u + v. Returns (s, t) with s + t == u + v exactly."""
    s = u + v
    up = s - v
    vpp = s - up
    up = up - u
    vpp = vpp - v
    return s, -(up + vpp)


def _ang_round(x):
    z = 1 / 16
    y = x.abs()
    y = W(y < z, z - (z - y), y)
    return W(x == 0, torch.zeros_like(x), W(x < 0, -y, y))


def _ang_normalize(x):
    r, _ = _remquo(x, 360.0)
    return W(r != -180, r, torch.full_like(r, 180.0))


def _ang_diff(x, y):
    """Math::AngDiff: (y - x) reduced to [-180, 180] as the pair (result, error)."""
    rx, _ = _remquo(-x, 360.0)
    ry, _ = _remquo(y, 360.0)
    s, t = _sum(rx, ry)
    d = _ang_normalize(s)
    return _sum(W((d == 180) & (t > 0), torch.full_like(d, -180.0), d), t)


def _sincosd(x):
    r, q = _remquo(x, 90.0)
    r = r * DEGREE
    s, c = torch.sin(r), torch.cos(r)
    q = q.to(torch.int64) & 3
    sinx = W(q == 0, s, W(q == 1, c, W(q == 2, -s, -c)))
    cosx = W(q == 0, c, W(q == 1, -s, W(q == 2, -c, s)))
    nz = x != 0
    return W(nz, sinx + 0.0, sinx), W(nz, cosx + 0.0, cosx)


def _atan2d(y, x):
    sw = y.abs() > x.abs()
    x, y = W(sw, y, x), W(sw, x, y)
    q = sw.to(torch.int64) * 2
    neg = x < 0
    x = W(neg, -x, x)
    q = q + neg.to(torch.int64)
    ang = JM.div(torch.atan2(y, x), DEGREE)
    ang = W(q == 1, W(y >= 0, 180.0 - ang, -180.0 - ang),
            W(q == 2, 90.0 - ang, W(q == 3, -90.0 + ang, ang)))
    return ang


def _norm(x, y):
    h = _hypot(x, y)
    return x / h, y / h


def _series(sinx, cosx, c, n):
    """Geodesic::SinCosSeries(sinp=true, ...) over c[1..n] (c is a list indexed from 1, c[0] unused)."""
    ar = 2 * (cosx - sinx) * (cosx + sinx)
    k = n + 1                                            # one beyond the last element
    y1 = torch.zeros_like(sinx)
    if n & 1:
        k -= 1
        y0 = c[k]
    else:
        y0 = torch.zeros_like(sinx)
    for _ in range(n // 2):
        k -= 1
        y1 = ar * y0 - y1 + c[k]
        k -= 1
        y0 = ar * y1 - y0 + c[k]
    return 2 * sinx * cosx * y0


class Geodesic:
    """Geodesic(a, f) for an oblate (or spherical) ellipsoid; every constant is computed as the C++ constructor does."""

    def __init__(self, a, f):
        if not f >= 0:
            raise NotImplementedError("prolate ellipsoids (f < 0) are not ported")
        self.a, self.f = a, f
        self.tiny = math.sqrt(_DBL_MIN)
        eps = 2.220446049250313e-16
        self.tol0 = eps
        self.tol1 = 200 * self.tol0
        self.tol2 = math.sqrt(self.tol0)
        self.tolb = self.tol0 * self.tol2
        self.xthresh = 1000 * self.tol2
        self.maxit2 = MAXIT1 + 53 + 10
        self.f1 = 1 - f
        self.e2 = f * (2 - f)
        self.ep2 = self.e2 / (self.f1 * self.f1)
        self.n = f / (2 - f)
        self.b = a * self.f1
        self.etol2 = 0.1 * self.tol2 / math.sqrt(max(0.001, abs(f)) * min(1.0, 1 - f / 2) / 2)
        n = self.n
        self.A3x = []
        for g in _A3:                                    # A3coeff, order 6
            m = len(g) - 2
            self.A3x.append(_polyval([float(v) for v in g[:m + 1]], n) / g[m + 1])
        self.C3x = []                                    # C3coeff: C3x[l] = list of the polynomials of C3[l], j = 5 .. l
        o = 0
        for l in range(1, NORDER):
            row = []
            for j in range(NORDER - 1, l - 1, -1):
                g = _C3[o]
                o += 1
                m = len(g) - 2
                row.append(_polyval([float(v) for v in g[:m + 1]], n) / g[m + 1])
            self.C3x.append(row)
        self.unfinished = None

    # ---- series coefficients (static in eps) ----
    @staticmethod
    def _a1m1f(eps):
        g = _A1M1[0]
        t = JM.div(_polyval([float(v) for v in g[:NORDER // 2 + 1]], eps * eps), g[NORDER // 2 + 1])
        return (t + eps) / (1 - eps)

    @staticmethod
    def _a2m1f(eps):
        g = _A2M1[0]
        t = JM.div(_polyval([float(v) for v in g[:NORDER // 2 + 1]], eps * eps), g[NORDER // 2 + 1])
        return (t - eps) / (1 + eps)

    @staticmethod
    def _c12f(table, eps):
        eps2 = eps * eps
        d = eps
        c = [None]
        for l in range(1, NORDER + 1):
            g = table[l - 1]
            m = (NORDER - l) // 2
            c.append(JM.div(d * _polyval([float(v) for v in g[:m + 1]], eps2), g[m + 1]))
            d = d * eps
        return c

    def _a3f(self, eps):
        return _polyval(self.A3x, eps)

    def _c3f(self, eps):
        c = [None]
        mult = 1
        for l in range(1, NORDER):
            mult = mult * eps
            c.append(mult * _polyval(self.C3x[l - 1], eps))
        return c

    def _lengths(self, eps, sig12, ssig1, csig1, dn1, ssig2, csig2, dn2, dist, red):
        """Geodesic::Lengths with outmask DISTANCE (dist) and/or REDUCEDLENGTH (red). Returns (s12b, m12b)."""
        A1 = self._a1m1f(eps)
        Ca = self._c12f(_C1, eps)
        m0x = J12 = A2 = None
        if red:
            A2 = self._a2m1f(eps)
            Cb = self._c12f(_C2, eps)
            m0x = A1 - A2
            A2 = 1 + A2
        A1 = 1 + A1
        s12b = m12b = None
        if dist:
            B1 = _series(ssig2, csig2, Ca, NORDER) - _series(ssig1, csig1, Ca, NORDER)
            s12b = A1 * (sig12 + B1)
            if red:
                B2 = _series(ssig2, csig2, Cb, NORDER) - _series(ssig1, csig1, Cb, NORDER)
                J12 = m0x * sig12 + (A1 * B1 - A2 * B2)
        elif red:
            Cb = [None] + [A1 * Ca[l] - A2 * Cb[l] for l in range(1, NORDER + 1)]
            J12 = m0x * sig12 + (_series(ssig2, csig2, Cb, NORDER) - _series(ssig1, csig1, Cb, NORDER))
        if red:
            m12b = dn2 * (csig1 * ssig2) - dn1 * (ssig1 * csig2) - csig1 * csig2 * J12
        return s12b, m12b

    @staticmethod
    def _astroid(x, y):
        p = x * x
        q = y * y
        r = JM.div(p + q - 1, 6)
        S = p * q / 4
        r2 = r * r
        r3 = r * r2
        disc = S * (S + 2 * r3)
        # disc >= 0
        T3 = S + r3
        sq = torch.sqrt(disc)
        T3 = T3 + W(T3 < 0, -sq, sq)
        T = _cbrt(T3)
        u_pos = r + (T + W(T != 0, r2 / T, torch.zeros_like(T)))
        # disc < 0
        ang = torch.atan2(torch.sqrt(-disc), -(S + r3))
        u_neg = r + 2 * r * torch.cos(JM.div(ang, 3))
        u = W(disc >= 0, u_pos, u_neg)
        v = torch.sqrt(u * u + q)
        uv = W(u < 0, q / (v - u), u + v)
        w = (uv - q) / (2 * v)
        k = uv / (torch.sqrt(uv + w * w) + w)
        return W(~((q == 0) & (r <= 0)), k, torch.zeros_like(k))

    def _lambda12(self, sbet1, cbet1, dn1, sbet2, cbet2, dn2, salp1, calp1, slam120, clam120, diffp):
        """Geodesic::Lambda12. Returns (lam12, dlam12, salp2, calp2, sig12, ssig1, csig1, ssig2, csig2, eps, domg12)."""
        calp1 = W((sbet1 == 0) & (calp1 == 0), torch.full_like(calp1, -self.tiny), calp1)
        salp0 = salp1 * cbet1
        calp0 = _hypot(calp1, salp1 * sbet1)
        ssig1 = sbet1
        somg1 = salp0 * sbet1
        csig1 = comg1 = calp1 * cbet1
        ssig1, csig1 = _norm(ssig1, csig1)
        salp2 = W(cbet2 != cbet1, salp0 / cbet2, salp1)
        sq = calp1 * cbet1
        inner = W(cbet1 < -sbet1, (cbet2 - cbet1) * (cbet1 + cbet2), (sbet1 - sbet2) * (sbet1 + sbet2))
        calp2 = W((cbet2 != cbet1) | (sbet2.abs() != -sbet1), torch.sqrt(sq * sq + inner) / cbet2, calp1.abs())
        ssig2 = sbet2
        somg2 = salp0 * sbet2
        csig2 = comg2 = calp2 * cbet2
        ssig2, csig2 = _norm(ssig2, csig2)
        sig12 = torch.atan2(_max0(csig1 * ssig2 - ssig1 * csig2), csig1 * csig2 + ssig1 * ssig2)
        somg12 = _max0(comg1 * somg2 - somg1 * comg2)
        comg12 = comg1 * comg2 + somg1 * somg2
        eta = torch.atan2(somg12 * clam120 - comg12 * slam120, comg12 * clam120 + somg12 * slam120)
        k2 = calp0 * calp0 * self.ep2
        eps = k2 / (2 * (1 + torch.sqrt(1 + k2)) + k2)
        Ca = self._c3f(eps)
        B312 = _series(ssig2, csig2, Ca, NORDER - 1) - _series(ssig1, csig1, Ca, NORDER - 1)
        domg12 = -self.f * self._a3f(eps) * salp0 * (sig12 + B312)
        lam12 = eta + domg12
        dlam12 = None
        if diffp:
            _, m12b = self._lengths(eps, sig12, ssig1, csig1, dn1, ssig2, csig2, dn2, False, True)
            alt = m12b * JM.rdiv(self.f1, calp2 * cbet2)
            eq = (-2 * self.f1) * dn1 / sbet1                # - 2 * _f1 * dn1 / sbet1
            dlam12 = W(calp2 == 0, eq, alt)
        return lam12, dlam12, salp2, calp2, sig12, ssig1, csig1, ssig2, csig2, eps, domg12

    def _inverse_start(self, sbet1, cbet1, dn1, sbet2, cbet2, dn2, lam12, slam12, clam12):
        """Geodesic::InverseStart (f >= 0). Returns (sig12, salp1, calp1, salp2, calp2, dnm); sig12 < 0: not a short line."""
        f1, ep2 = self.f1, self.ep2
        sbet12 = sbet2 * cbet1 - cbet2 * sbet1
        cbet12 = cbet2 * cbet1 + sbet2 * sbet1
        sbet12a = sbet2 * cbet1 + cbet2 * sbet1
        shortline = (cbet12 >= 0) & (sbet12 < 0.5) & (cbet2 * lam12 < 0.5)
        sbetm2 = (sbet1 + sbet2) * (sbet1 + sbet2)
        sbetm2 = sbetm2 / (sbetm2 + (cbet1 + cbet2) * (cbet1 + cbet2))
        dnm_s = torch.sqrt(1 + ep2 * sbetm2)
        omg12 = lam12 / (f1 * dnm_s)
        somg12 = W(shortline, torch.sin(omg12), slam12)
        comg12 = W(shortline, torch.cos(omg12), clam12)
        dnm = W(shortline, dnm_s, torch.ones_like(dnm_s))
        salp1 = cbet2 * somg12
        pos = comg12 >= 0
        calp1 = W(pos, sbet12 + cbet2 * sbet1 * (somg12 * somg12) / (1 + comg12),
                  sbet12a - cbet2 * sbet1 * (somg12 * somg12) / (1 - comg12))
        ssig12 = _hypot(salp1, calp1)
        csig12 = sbet1 * sbet2 + cbet1 * cbet2 * comg12
        sig12 = torch.full_like(salp1, -1.0)
        c_short = shortline & (ssig12 < self.etol2)
        salp2 = cbet1 * somg12
        calp2 = sbet12 - cbet1 * sbet2 * W(pos, (somg12 * somg12) / (1 + comg12), 1 - comg12)
        salp2, calp2 = _norm(salp2, calp2)
        sig12 = W(c_short, torch.atan2(ssig12, csig12), sig12)
        # the astroid branch
        skip = (abs(self.n) > 0.1) | (csig12 >= 0) | (ssig12 >= 6 * abs(self.n) * PI * (cbet1 * cbet1))
        c_ast = ~c_short & ~skip
        if probe.ON:
            probe.hit("geodesic.short_start", c_short)
            probe.hit("geodesic.astroid_branch", c_ast)
        s1 = salp1
        c1 = calp1
        if (not probe.ON) or bool(c_ast.any()):
            lam12x = torch.atan2(-slam12, -clam12)
            k2 = sbet1 * sbet1 * ep2
            eps = k2 / (2 * (1 + torch.sqrt(1 + k2)) + k2)
            lamscale = self.f * cbet1 * self._a3f(eps) * PI
            betscale = lamscale * cbet1
            x = lam12x / lamscale
            y = sbet12a / betscale
            edge = (y > -self.tol1) & (x > -1 - self.xthresh)
            if probe.ON:
                probe.hit("geodesic.astroid_edge", edge[c_ast])
            salp1e = W(-x < 1.0, -x, torch.ones_like(x))        # std::min(1, -x)
            calp1e = -torch.sqrt(1 - salp1e * salp1e)
            k = self._astroid(x, y)
            omg12a = lamscale * (-x * k / (1 + k))
            somg12a = torch.sin(omg12a)
            comg12a = -torch.cos(omg12a)
            salp1a = cbet2 * somg12a
            calp1a = sbet12a - cbet2 * sbet1 * (somg12a * somg12a) / (1 - comg12a)
            s1 = W(c_ast, W(edge, salp1e, salp1a), s1)
            c1 = W(c_ast, W(edge, calp1e, calp1a), c1)
        # a short line keeps its own salp1/calp1 (computed above), the astroid ones replace them, otherwise unchanged
        ok = ~(s1 <= 0)
        n1, n2 = _norm(s1, c1)
        salp1 = W(ok, n1, torch.ones_like(n1))
        calp1 = W(ok, n2, torch.zeros_like(n2))
        return sig12, salp1, calp1, salp2, calp2, dnm

    def inverse(self, lat1, lon1, lat2, lon2, iters=None):
        """Geodesic::Inverse(lat1, lon1, lat2, lon2, s12, azi1, azi2): degrees in (tensors of one shape, |lat| <= 90),
        s12 in the unit of `a`, azi1/azi2 in degrees. iters=None: iterate until every row has converged (one host sync
        per iteration, at most 83 like the C++); iters=N: exactly N iterations, no sync; rows that needed more are
        flagged in self.unfinished. While a CUDA graph is being captured iters defaults to GRAPH_ITERS."""
        if iters is None and lat1.is_cuda and torch.cuda.is_current_stream_capturing():
            iters = GRAPH_ITERS
        f, f1, tiny, tol0 = self.f, self.f1, self.tiny, self.tol0
        one = torch.ones_like(lat1)
        zero = torch.zeros_like(lat1)

        def full(v):
            return torch.full_like(lat1, v)
        lon12, lon12s = _ang_diff(lon1, lon2)
        lonsign = W(lon12 >= 0, one, -one)
        lon12 = lonsign * _ang_round(lon12)
        lon12s = _ang_round((180 - lon12) - lonsign * lon12s)
        lam12 = lon12 * DEGREE
        big = lon12 > 90
        s_, c_ = _sincosd(W(big, lon12s, lon12))
        slam12 = s_
        clam12 = W(big, -c_, c_)
        lat1 = _ang_round(W(lat1.abs() > 90, torch.full_like(lat1, float("nan")), lat1))
        lat2 = _ang_round(W(lat2.abs() > 90, torch.full_like(lat2, float("nan")), lat2))
        sw = lat1.abs() < lat2.abs()
        swapp = W(sw, -one, one)
        lonsign = W(sw, -lonsign, lonsign)
        lat1, lat2 = W(sw, lat2, lat1), W(sw, lat1, lat2)
        latsign = W(lat1 < 0, one, -one)
        lat1 = lat1 * latsign
        lat2 = lat2 * latsign
        sbet1, cbet1 = _sincosd(lat1)
        sbet1 = sbet1 * f1
        sbet1, cbet1 = _norm(sbet1, cbet1)
        cbet1 = W(tiny < cbet1, cbet1, full(tiny))
        sbet2, cbet2 = _sincosd(lat2)
        sbet2 = sbet2 * f1
        sbet2, cbet2 = _norm(sbet2, cbet2)
        cbet2 = W(tiny < cbet2, cbet2, full(tiny))
        c1 = cbet1 < -sbet1
        sbet2 = W(c1 & (cbet2 == cbet1), W(sbet2 < 0, sbet1, -sbet1), sbet2)
        cbet2 = W(~c1 & (sbet2.abs() == -sbet1), cbet1, cbet2)
        dn1 = torch.sqrt(1 + self.ep2 * (sbet1 * sbet1))
        dn2 = torch.sqrt(1 + self.ep2 * (sbet2 * sbet2))

        # ---- meridian: the end points are on one full meridian ----
        meridian = (lat1 == -90) | (slam12 == 0)
        csig1m = clam12 * cbet1
        csig2m = 1 * cbet2
        sig12m = torch.atan2(_max0(csig1m * sbet2 - sbet1 * csig2m), csig1m * csig2m + sbet1 * sbet2)
        s12m, m12m = self._lengths(self.n, sig12m, sbet1, csig1m, dn1, sbet2, csig2m, dn2, True, True)
        meridian_ok = meridian & ((sig12m < 1) | (m12m >= 0))
        z = (sig12m < 3 * tiny) | ((sig12m < tol0) & ((s12m < 0) | (m12m < 0)))
        s12m = W(z, zero, s12m) * self.b
        # ---- equator ----
        eq = ~meridian_ok & (sbet1 == 0) & (True if f <= 0 else (lon12s >= f * 180))
        s12e = self.a * lam12
        # ---- short lines / the start of Newton's method ----
        sig12s, salp1s, calp1s, salp2s, calp2s, dnm = self._inverse_start(
            sbet1, cbet1, dn1, sbet2, cbet2, dn2, lam12, slam12, clam12)
        cand = ~meridian_ok & ~eq
        short = cand & (sig12s >= 0)
        newton = cand & ~(sig12s >= 0)
        s12s = sig12s * self.b * dnm
        if probe.ON:
            probe.hit("geodesic.meridian", meridian_ok)
            probe.hit("geodesic.meridian_demoted", (meridian & ~meridian_ok)[meridian])
            probe.hit("geodesic.meridian_zero", z[meridian_ok])
            probe.hit("geodesic.equator", eq)
            probe.hit("geodesic.short_line", short)
            probe.hit("geodesic.newton", newton)
            probe.hit("geodesic.swapped", sw)
            probe.hit("geodesic.lon_over_90", big)
        # ---- Newton's method with the bracket, all rows at once ----
        salp1, calp1 = salp1s, calp1s
        salp1a, calp1a, salp1b, calp1b = full(tiny), one, full(tiny), -one
        tripn = torch.zeros_like(newton)
        tripb = torch.zeros_like(newton)
        salp2n, calp2n, sig12n, ssig1, csig1, ssig2, csig2, eps = zero, zero, zero, zero, zero, zero, zero, zero
        active = newton
        limit = self.maxit2 if iters is None else min(iters, self.maxit2)
        for numit in range(limit):
            if iters is None and not bool(active.any()):
                break
            diffp = numit < MAXIT1
            (v, dv, salp2_i, calp2_i, sig12_i, ssig1_i, csig1_i, ssig2_i, csig2_i, eps_i, _) = self._lambda12(
                sbet1, cbet1, dn1, sbet2, cbet2, dn2, salp1, calp1, slam12, clam12, diffp)
            salp2n, calp2n, sig12n = W(active, salp2_i, salp2n), W(active, calp2_i, calp2n), W(active, sig12_i, sig12n)
            ssig1, csig1 = W(active, ssig1_i, ssig1), W(active, csig1_i, csig1)
            ssig2, csig2, eps = W(active, ssig2_i, ssig2), W(active, csig2_i, csig2), W(active, eps_i, eps)
            stop = tripb | ~(v.abs() >= W(tripn, full(8 * tol0), full(1 * tol0)))
            run = active & ~stop
            late = numit > MAXIT1
            ratio = calp1 / salp1
            cond_b = (v > 0) & (late | (ratio > calp1b / salp1b))
            cond_a = ~cond_b & (v < 0) & (late | (ratio < calp1a / salp1a))
            ub, ua = run & cond_b, run & cond_a
            salp1b, calp1b = W(ub, salp1, salp1b), W(ub, calp1, calp1b)
            salp1a, calp1a = W(ua, salp1, salp1a), W(ua, calp1, calp1a)
            if diffp:
                dalp1 = -v / dv
                sd, cd = torch.sin(dalp1), torch.cos(dalp1)
                nsalp1 = salp1 * cd + calp1 * sd
                take = run & (dv > 0) & (nsalp1 > 0) & (dalp1.abs() < PI)
                tn1, tn2 = _norm(nsalp1, calp1 * cd - salp1 * sd)
                tripn_t = v.abs() <= 16 * tol0
            else:
                take = torch.zeros_like(run)
            mid = run & ~take
            sm, cm = _norm((salp1a + salp1b) / 2, (calp1a + calp1b) / 2)
            tripb_m = ((salp1a - sm).abs() + (calp1a - cm) < self.tolb) | ((sm - salp1b).abs() + (cm - calp1b) < self.tolb)
            if probe.ON:
                probe.hit("geodesic.newton_step", take[run])
                probe.hit("geodesic.newton_bisect", mid[run])
                probe.hit("geodesic.newton_late", torch.tensor(late))
                probe.hit("geodesic.newton_tripn", tripn[active])
                probe.hit("geodesic.newton_tripb", tripb[active])
            if diffp:
                salp1 = W(take, tn1, W(mid, sm, salp1))
                calp1 = W(take, tn2, W(mid, cm, calp1))
                tripn = W(take, tripn_t, W(mid, torch.zeros_like(tripn), tripn))
            else:
                salp1, calp1 = W(mid, sm, salp1), W(mid, cm, calp1)
                tripn = W(mid, torch.zeros_like(tripn), tripn)
            tripb = W(mid, tripb_m, tripb)
            active = run
        self.unfinished = active
        s12n, _ = self._lengths(eps, sig12n, ssig1, csig1, dn1, ssig2, csig2, dn2, True, False)
        s12n = s12n * self.b
        # ---- assemble ----
        s12 = W(meridian_ok, s12m, W(eq, s12e, W(short, s12s, s12n)))
        s12 = 0 + s12
        salp1 = W(meridian_ok, slam12, W(eq, one, W(short, salp1s, salp1)))
        calp1 = W(meridian_ok, clam12, W(eq, zero, W(short, calp1s, calp1)))
        salp2 = W(meridian_ok, zero, W(eq, one, W(short, salp2s, salp2n)))
        calp2 = W(meridian_ok, one, W(eq, zero, W(short, calp2s, calp2n)))
        salp1, salp2 = W(sw, salp2, salp1), W(sw, salp1, salp2)
        calp1, calp2 = W(sw, calp2, calp1), W(sw, calp1, calp2)
        salp1 = salp1 * (swapp * lonsign)
        calp1 = calp1 * (swapp * latsign)
        salp2 = salp2 * (swapp * lonsign)
        calp2 = calp2 * (swapp * latsign)
        return s12, _atan2d(salp1, calp1), _atan2d(salp2, calp2)


_EARTH = None


def earth():
    """The Geodesic FGLocation builds on every call: Geodesic(a, 1 - ec) of the planet JSBSim's FGInertial sets."""
    global _EARTH
    if _EARTH is None:
        from gpufdm import inertial
        _EARTH = Geodesic(inertial.ELLIPSE.a, 1 - inertial.ELLIPSE.ec)
    return _EARTH
