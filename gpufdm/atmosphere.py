"""FGStandardAtmosphere (1976 US Standard Atmosphere) as JSBSim 1.3.1 runs it for the F-16, batched in torch float64.

Port of ref/jsbsim-1.3.1/src/models/FGAtmosphere.cpp and atmosphere/FGStandardAtmosphere.cpp, specialised to what
the F-16 setup actually uses:
- no temperature bias, no graded delta-T, no pressure/temperature override, no humidity set by the user.
  With those at their defaults, TemperatureBias = TemperatureDeltaGradient = 0 and VaporMassFraction stays 0,
  so Reng = Rdry. Every "+ 0.0" / "- 0.0 * x" term in the C++ is an exact no-op and is left out.
- Input: "position/h-sl-ft" (FGPropagate::GetAltitudeASL, geometric). Atmosphere runs right after Propagate in
  FGFDMExec's model order, so within one golden frame the atmosphere outputs are a pure function of that frame's
  h-sl-ft.

Outputs (JSBSim property names): atmosphere/{T-R, P-psf, rho-slugs_ft3, a-fps, theta, sigma, delta, a-ratio,
pressure-altitude, density-altitude, T-sl-R, rho-sl-slugs_ft3, a-sl-fps, P-sl-psf, saturated-vapor-pressure-psf,
vapor-pressure-psf, RH, vapor-fraction-ppm, dew-point-R, delta-T, SL-graded-delta-T}.
Internal (not properties; FGAuxiliary reads them): "_atm/kinematic-viscosity", "_atm/absolute-viscosity".

The constants are evaluated with the same expressions (same operation order) as the C++ constexprs, so they are
bit-identical to JSBSim's. Table lookups follow FGTable::GetValue exactly (clamp at the ends, linear in between).
"""
import math

import torch

from gpufdm import jsbmath as JM

# ---- FGJSBBase / FGAtmosphere / FGStandardAtmosphere constants (same expressions as the C++) ----
fttom = 0.3048
kgtoslug = 0.06852168
psftopa = 47.88


def KelvinToRankine(k):
    return k * 1.8


def RankineToCelsius(r):
    return JM.div(r - 491.67, 1.8)


def CelsiusToRankine(c):
    return c * 1.8 + 491.67


SHRatio = 1.4
SutherlandConstant = 198.72
Beta = 2.269690E-08
Rstar = 8.31432 * kgtoslug / KelvinToRankine(fttom * fttom)
Mair = 28.9645 * kgtoslug / 1000.0
Mwater = 18.016 * kgtoslug / 1000.0
g0 = 9.80665 / fttom
Rdry = Rstar / Mair
Rwater = Rstar / Mwater
Reng = Rdry                        # VaporMassFraction == 0 → (0*Rwater + Rdry)/(1 + 0) == Rdry exactly
EarthRadius = 6356766.0 / fttom
VP_a, VP_b, VP_c = 611.2 / psftopa, 17.62, 243.12   # Magnus formula (vapor pressure)

# StdAtmosTemperatureTable: geopotential altitude (ft) → temperature (R)
_H = [0.0000, 36089.2388, 65616.7979, 104986.8766, 154199.4751, 167322.8346, 232939.6325, 278385.8268, 298556.4304]
_T = [518.67, 389.97, 389.97, 411.57, 487.17, 487.17, 386.37, 336.5028, 336.5028]
NROWS = len(_H)
# MaxVaporMassFraction table (ppm) — only its effect on Reng matters, and with VaporMassFraction = 0 it has none.

LapseRates = [(_T[i + 1] - _T[i]) / (_H[i + 1] - _H[i]) - 0.0 for i in range(NROWS - 1)]
StdSLpressure = 2116.228
StdSLtemperature = _T[0]


def _std_breakpoints():
    pb = [0.0] * NROWS
    pb[0] = StdSLpressure
    for b in range(NROWS - 1):
        Tmb = _T[b] + 0.0 + (_H[-1] - _H[b]) * 0.0
        dH = _H[b + 1] - _H[b]
        if LapseRates[b] != 0.0:
            Exp = g0 / (Rdry * LapseRates[b])
            factor = Tmb / (Tmb + LapseRates[b] * dH)
            pb[b + 1] = pb[b] * math.pow(factor, Exp)
        else:
            pb[b + 1] = pb[b] * math.exp(-g0 * dH / (Rdry * Tmb))
    return pb


PressureBreakpoints = _std_breakpoints()
StdDensityBreakpoints = [PressureBreakpoints[i] / (Rdry * _T[i]) for i in range(NROWS)]
SLtemperature = StdSLtemperature
SLpressure = StdSLpressure
SLdensity = StdSLpressure / (Rdry * StdSLtemperature)
SLsoundspeed = math.sqrt(SHRatio * Rdry * StdSLtemperature)


# ---- batched helpers ----

def table1d(x, y, key):
    """FGTable::GetValue(key) for a 1-D table, batched. x, y: 1-D float64 tensors (x strictly increasing)."""
    n = x.shape[0]
    r = torch.searchsorted(x, key.contiguous(), right=False).clamp(1, n - 1)   # first r with x[r] >= key
    x0, x1, y0, y1 = x[r - 1], x[r], y[r - 1], y[r]
    v = (key - x0) / (x1 - x0) * (y1 - y0) + y0
    v = torch.where(key <= x[0], y[0], v)
    return torch.where(key >= x[n - 1], y[n - 1], v)


def geopotential(h):
    return (h * EarthRadius) / (EarthRadius + h)


def geometric(hp):
    return (hp * EarthRadius) / (EarthRadius - hp)


class Atmosphere:
    def __init__(self, device="cpu"):
        f = lambda v: torch.tensor(v, dtype=torch.float64, device=device)  # noqa: E731
        self.H, self.T = f(_H), f(_T)
        self.L = f(LapseRates)
        self.PB = f(PressureBreakpoints)
        self.DB = f(StdDensityBreakpoints)
        self.Hinner = self.H[1:NROWS - 1]          # the breakpoints the layer search in GetPressure tests against

    def temperature(self, h):
        """FGStandardAtmosphere::GetTemperature(geometric h)."""
        gp = geopotential(h)
        below = self.T[0] + gp * self.L[0]
        return torch.where(gp >= 0.0, table1d(self.H, self.T, gp), below)

    def pressure(self, h):
        """FGStandardAtmosphere::GetPressure(geometric h)."""
        gp = geopotential(h)
        b = torch.searchsorted(self.Hinner, gp.contiguous(), right=True)     # # of inner breakpoints <= gp
        base = self.H[b]
        Tmb = self.temperature(geometric(base))                              # the C++ goes through both conversions
        dH = gp - base
        L = self.L[b]
        Lnz = torch.where(L != 0.0, L, torch.ones_like(L))
        p_grad = self.PB[b] * torch.pow(Tmb / (Tmb + Lnz * dH), torch.full_like(Lnz, g0) / (Rdry * Lnz))
        p_iso = self.PB[b] * torch.exp(-g0 * dH / (Rdry * Tmb))
        return torch.where(L != 0.0, p_grad, p_iso)

    def _inverse_altitude(self, v, BP, exp_grad, grad_form):
        """shared by CalculatePressureAltitude / CalculateDensityAltitude (BP decreasing)."""
        b = (v.unsqueeze(-1) < BP[1:NROWS - 1]).sum(-1)       # first b with v >= BP[b+1], capped at NROWS-2
        Tmb, Hb, L, B0 = self.T[b], self.H[b], self.L[b], BP[b]
        Lnz = torch.where(L != 0.0, L, torch.ones_like(L))
        alt_grad = Hb + (Tmb / Lnz) * (torch.pow(v / B0, exp_grad(Lnz)) - 1)
        alt_iso = Hb + JM.div(-Rdry * Tmb, g0) * torch.log(v / B0)
        return geometric(torch.where(L != 0.0, alt_grad, alt_iso))

    def step(self, P):
        h = P["position/h-sl-ft"]
        T = self.temperature(h).clamp_min(KelvinToRankine(1.0))              # ValidateTemperature
        p = self.pressure(h).clamp_min(1e-15 * 0.0208854342)                  # ValidatePressure (1e-15 Pa)
        rho = p / (Reng * T)
        a = torch.sqrt(SHRatio * Reng * T)
        visc = Beta * torch.pow(T, 1.5) / (SutherlandConstant + T)
        P["atmosphere/T-R"] = T
        P["atmosphere/P-psf"] = p
        P["atmosphere/rho-slugs_ft3"] = rho
        P["atmosphere/a-fps"] = a
        P["atmosphere/theta"] = JM.div(T, SLtemperature)
        P["atmosphere/sigma"] = JM.div(rho, SLdensity)
        P["atmosphere/delta"] = JM.div(p, SLpressure)
        P["atmosphere/a-ratio"] = JM.div(a, SLsoundspeed)
        P["atmosphere/pressure-altitude"] = self._inverse_altitude(p, self.PB, lambda L: JM.div(-Rdry * L, g0), True)
        P["atmosphere/density-altitude"] = self._inverse_altitude(
            rho, self.DB, lambda L: -1.0 / (1.0 + JM.rdiv(g0, Rdry * L)), False)
        P["_atm/absolute-viscosity"] = visc
        P["_atm/kinematic-viscosity"] = visc / rho
        Tc = RankineToCelsius(T)
        P["atmosphere/saturated-vapor-pressure-psf"] = VP_a * torch.exp(VP_b * Tc / (VP_c + Tc))
        z = torch.zeros_like(h)
        # no humidity (VaporMassFraction = 0): the vapor pressure and everything derived from it is 0 for a finite
        # pressure and NaN for a NaN one (Pressure * 0)
        vp = p * 0.0 / (0.0 + Rdry / Rwater)
        P["atmosphere/vapor-pressure-psf"] = vp
        P["atmosphere/RH"] = 100.0 * vp / P["atmosphere/saturated-vapor-pressure-psf"]
        P["atmosphere/vapor-fraction-ppm"] = z.clone()
        x = torch.log(vp / VP_a)
        P["atmosphere/dew-point-R"] = torch.where(vp <= 0.0, torch.full_like(h, CelsiusToRankine(-VP_c)),
                                                  CelsiusToRankine(VP_c * x / (VP_b - x)))
        P["atmosphere/delta-T"] = z.clone()
        P["atmosphere/SL-graded-delta-T"] = z.clone()
        for k, v in (("T-sl-R", SLtemperature), ("rho-sl-slugs_ft3", SLdensity), ("a-sl-fps", SLsoundspeed),
                     ("P-sl-psf", SLpressure)):
            P["atmosphere/" + k] = torch.full_like(h, v)


_default = {}


def step(P):
    dev = P["position/h-sl-ft"].device
    if dev not in _default:
        _default[dev] = Atmosphere(dev)
    _default[dev].step(P)
