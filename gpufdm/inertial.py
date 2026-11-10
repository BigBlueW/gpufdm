"""FGInertial (JSBSim 1.3.1, default Earth): WGS84 constants, J2 gravity, altitude AGL over a flat-terrain ellipsoid.

f16.xml loads no planet file, so the constructor defaults apply: gtWGS84 gravity (GetGravityJ2), rotation rate
7.292115e-5 rad/s, GM 14.0764417572e15 ft³/s², J2 1.08262982e-3, a 20925646.32546 ft, b 20855486.5951 ft,
terrain elevation 0 (FGDefaultGroundCallback).
Runs right after Propagate (model order Propagate, Input, Inertial, ...), on the new location.
"""
import torch

from gpufdm import jsbmath as JM

RotationRate = 0.00007292115
GM = 14.0764417572E15
J2 = 1.08262982E-03
A = 20925646.32546
B = 20855486.5951
ELLIPSE = JM.Ellipse(A, B)
TERRAIN_ELEVATION = 0.0


def omega_planet(like):
    z = torch.zeros_like(like)
    return [z, z, torch.full_like(like, RotationRate)]


def gravity_j2(ecef, loc):
    """FGInertial::GetGravityJ2(position): ECEF gravity vector (ft/s²). loc = JM.location(ecef)."""
    r = loc["radius"]
    sinLat = torch.sin(loc["lat"])                 # geocentric latitude (FGLocation::GetLatitude)
    adivr = JM.rdiv(A, r)
    preCommon = 1.5 * J2 * adivr * adivr
    xy = 1.0 - 5.0 * (sinLat * sinLat)
    z = 3.0 - 5.0 * (sinLat * sinLat)
    GMOverr2 = JM.rdiv(GM, r * r)
    return [-GMOverr2 * ((1.0 + (preCommon * xy)) * ecef[0] / r),
            -GMOverr2 * ((1.0 + (preCommon * xy)) * ecef[1] / r),
            -GMOverr2 * ((1.0 + (preCommon * z)) * ecef[2] / r)]


def altitude_agl(loc):
    """FGDefaultGroundCallback::GetAGLevel: geodetic altitude − terrain elevation."""
    return loc["geod_alt"] - TERRAIN_ELEVATION


def step(P):
    """Writes _inertial/grav[i] (ECEF) and accelerations/gravity-ft_sec2 from position/ecef-{x,y,z}-ft."""
    ecef = [P["position/ecef-x-ft"], P["position/ecef-y-ft"], P["position/ecef-z-ft"]]
    g = gravity_j2(ecef, JM.location(ecef, ELLIPSE))
    for i in range(3):
        P[f"_inertial/grav[{i}]"] = g[i]
    P["accelerations/gravity-ft_sec2"] = JM.mag(g)
