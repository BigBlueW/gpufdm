"""FGAuxiliary (JSBSim 1.3.1, models/FGAuxiliary.cpp::Run) batched in torch float64.

Port of the parts the F-16 uses: airspeeds (vt, vc compressible, ve), alpha/beta and their rates, qbar, Mach,
Reynolds number, Euler rates, aero pqr/uvw, ground speed/track/flight-path angle, total temperature/pressure,
Nx/Ny/Nz, pilot acceleration at the eyepoint, h/b, load factor. No turbulence; the (tiny, IC-generated) steady
wind is honoured. Not ported (not used by the F-16 or the packet, and they need
FGLocation geodesy): position/vrp-*, position/from-start-neu-*, position/distance-from-start-* (gpufdm.geodesic).

Model order in FGFDMExec::Run: Propagate, Input, Inertial, Atmosphere, Winds, Systems, MassBalance, **Auxiliary**,
Propulsion, Aerodynamics, ..., Accelerations. So when this runs, P must hold:
  current frame   velocities/{u,v,w}-fps, velocities/{p,q,r}-rad_sec, velocities/{pi,qi,ri}-rad_sec,
                  velocities/v-{north,east,down}-fps, attitude/{phi,theta}-rad, position/h-agl-ft, Tl2b[i,j]
                  (NED→body, row i col j), atmosphere/* + _atm/kinematic-viscosity (atmosphere.step),
                  atmosphere/total-wind-{north,east,down}-fps,
                  inertia/cg-{x,y,z}-in (MassBalance ran just before)
  previous frame  accelerations/{u,v,w}dot-ft_sec2, accelerations/{p,q,r}idot-rad_sec2,
                  _acc/body-accel-{x,y,z} (FGAccelerations::vBodyAccel = Force/Mass, not a property),
                  forces/fwz-aero-lbs (FGAerodynamics::vFw(eLift))
  constants       metrics/{bw-ft, cbarw-ft}, metrics/eyepoint-{x,y,z}-in, metrics/aero-rp-{x,y,z}-in
Operation order follows the C++ (FGColumnVector3 / FGMatrix33 operators, vector / s == vector * (1/s)) so results
match JSBSim to the last bit wherever libm agrees.
"""
import math

import torch

from gpufdm import jsbmath as JM

fttom = 0.3048
inchtoft = 1.0 / 12.0
ktstofps = 1852. / (3600 * fttom)
fpstokts = 1.0 / ktstofps
radtodeg = 180. / math.pi
slugtolb = 32.174049
SHRatio = 1.4
gAccelReference = 9.80665 / fttom                   # FGInertial::GetStandardGravity
StdDaySLtemperature = 518.67
StdDaySLpressure = 2116.228
kgtoslug = 0.06852168
_Rstar = 8.31432 * kgtoslug / ((fttom * fttom) * 1.8)
_Mair = 28.9645 * kgtoslug / 1000.0
Reng0 = _Rstar / _Mair
StdDaySLsoundspeed = math.sqrt(SHRatio * Reng0 * StdDaySLtemperature)
StdDaySLdensity = StdDaySLpressure / (Reng0 * StdDaySLtemperature)


def pitot_total_pressure(mach, pressure):
    """FGAuxiliary::PitotTotalPressure."""
    a = (SHRatio - 1.0) / 2.0
    b = SHRatio / (SHRatio - 1.0)
    c = 2.0 * b
    d = 1.0 / (SHRatio - 1.0)
    coeff = math.pow(0.5 * (SHRatio + 1.0), b) * math.pow((SHRatio + 1.0) / (SHRatio - 1.0), d)
    sub = pressure * torch.pow(1.0 + a * mach * mach, b)
    sup = pressure * coeff * torch.pow(mach, c) / torch.pow(c * mach * mach - 1.0, d)
    out = torch.where(mach < 1, sub, sup)
    return torch.where(mach < 0, pressure, out)


def mach_from_impact_pressure(qc, pressure):
    """FGAuxiliary::MachFromImpactPressure (Rayleigh pitot formula, 10 fixed-point iterations when supersonic)."""
    a = 2.0 / (SHRatio - 1.0)
    b = (SHRatio - 1.0) / SHRatio
    c = 2.0 / b
    d = 0.5 * a
    coeff = math.pow(0.5 * (SHRatio + 1.0), -0.25 * c) * math.pow(0.5 * (SHRatio + 1.0) / SHRatio, -0.5 * d)
    A = (qc / pressure if torch.is_tensor(pressure) else JM.div(qc, pressure)) + 1
    M = torch.sqrt(a * (torch.pow(A, b) - 1.0))
    sup = M > 1.0
    Ms = M
    for _ in range(10):
        Ms = coeff * torch.sqrt(A * torch.pow(1 - 1.0 / (c * Ms * Ms), d))
    return torch.where(sup, Ms, M)


def _mv(M, v):
    """FGMatrix33 * FGColumnVector3 with JSBSim's accumulation order: ((v1*M_i1) + v2*M_i2) + v3*M_i3."""
    return [(v[0] * M[i][0] + v[1] * M[i][1]) + v[2] * M[i][2] for i in range(3)]


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _struct_to_body(P, prefix):
    """FGMassBalance::StructuralToBody(r) with r = metrics/<prefix>-{x,y,z}-in and the current CG."""
    cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
    r = [P[f"metrics/{prefix}-{a}-in"] for a in "xyz"]
    return [inchtoft * (cg[0] - r[0]), inchtoft * (r[1] - cg[1]), inchtoft * (cg[2] - r[2])]


def step(P, want=None):
    u, v, w = P["velocities/u-fps"], P["velocities/v-fps"], P["velocities/w-fps"]
    p, q, r = P["velocities/p-rad_sec"], P["velocities/q-rad_sec"], P["velocities/r-rad_sec"]
    phi, tht = P["attitude/phi-rad"], P["attitude/theta-rad"]
    cphi, sphi, ctht = torch.cos(phi), torch.sin(phi), torch.cos(tht)
    # Propagate's GetSinEuler(eTht) = -T(1,3) of the local quaternion; sin(theta) when P only has golden properties
    stht = P["_prop/sin-theta"] if "_prop/sin-theta" in P else torch.sin(tht)

    # Euler rates (the C++ leaves psi/phi rates at their previous values when cos(theta) == 0 exactly)
    thtdot = q * cphi - r * sphi
    psidot = (q * sphi + r * cphi) / ctht
    phidot = p + psidot * stht
    P["velocities/thetadot-rad_sec"] = thtdot
    P["velocities/psidot-rad_sec"] = psidot
    P["velocities/phidot-rad_sec"] = phidot

    # vAeroPQR = vPQR − TurbPQR (no turbulence: exact); vAeroUVW = vUVW − Tl2b·TotalWindNED.
    # The wind is NOT always exactly zero: FGInitialCondition leaves ~1e-13 fps of wind when it resolves vc-kts at a
    # heading (seen in every duel run), and FGAuxiliary subtracts it. Keep the term so the port stays bit-exact.
    P["velocities/p-aero-rad_sec"], P["velocities/q-aero-rad_sec"], P["velocities/r-aero-rad_sec"] = p, q, r
    Tl2b = [[P[f"Tl2b[{i},{j}]"] for j in range(3)] for i in range(3)]
    wind = [P["atmosphere/total-wind-north-fps"], P["atmosphere/total-wind-east-fps"],
            P["atmosphere/total-wind-down-fps"]]
    wb = _mv(Tl2b, wind)
    u, v, w = u - wb[0], v - wb[1], w - wb[2]
    P["velocities/u-aero-fps"], P["velocities/v-aero-fps"], P["velocities/w-aero-fps"] = u, v, w

    ud, vd, wd = (P["accelerations/udot-ft_sec2"], P["accelerations/vdot-ft_sec2"], P["accelerations/wdot-ft_sec2"])
    U2, V2, W2 = u * u, v * v, w * w
    mUW = U2 + W2
    Vt2 = mUW + V2
    Vt = torch.sqrt(Vt2)
    zero = torch.zeros_like(Vt)
    ok_vt, ok_uw = Vt > 0.001, (Vt > 0.001) & (mUW >= 1E-6)
    beta = torch.where(ok_vt, torch.atan2(v, torch.sqrt(mUW)), zero)
    alpha = torch.where(ok_uw, torch.atan2(w, u), zero)
    Vtdot = (u * ud + v * vd + w * wd) / Vt
    adot = torch.where(ok_uw, (u * wd - w * ud) / mUW, zero)
    bdot = torch.where(ok_uw, (vd * Vt - v * Vtdot) / (Vt * torch.sqrt(mUW)), zero)

    ca, sa, cb, sb = torch.cos(alpha), torch.sin(alpha), torch.cos(beta), torch.sin(beta)
    Tw2b = [[ca * cb, -ca * sb, -sa], [sb, cb, zero], [sa * cb, -sa * sb, ca]]
    Tb2w = [[Tw2b[j][i] for j in range(3)] for i in range(3)]

    T, Pr, rho, a = (P["atmosphere/T-R"], P["atmosphere/P-psf"], P["atmosphere/rho-slugs_ft3"], P["atmosphere/a-fps"])
    Re = Vt * P["metrics/cbarw-ft"] / P["_atm/kinematic-viscosity"]
    densityD2 = 0.5 * rho
    qbar = densityD2 * Vt2
    Mach = Vt / a
    MachU = u / a
    vn, ve, vdn = P["velocities/v-north-fps"], P["velocities/v-east-fps"], P["velocities/v-down-fps"]
    Vground = torch.sqrt(vn * vn + ve * ve)
    psigt = torch.atan2(ve, vn)
    psigt = torch.where(psigt < 0.0, psigt + 2 * math.pi, psigt)
    gamma = torch.atan2(-vdn, Vground)
    tat = T * (1 + 0.2 * Mach * Mach)
    pt = pitot_total_pressure(Mach, Pr)
    qc = pt - Pr
    vcas = torch.where(Mach.abs() > 0.0, StdDaySLsoundspeed * mach_from_impact_pressure(qc, StdDaySLpressure), zero)
    veas = torch.where(Mach.abs() > 0.0, torch.sqrt(JM.div(2 * qbar, StdDaySLdensity)), zero)

    # load factors and pilot acceleration (vBodyAccel, pqr-i-dot from the previous frame's FGAccelerations)
    ba = [P["_acc/body-accel-x"], P["_acc/body-accel-y"], P["_acc/body-accel-z"]]
    inv_g = 1.0 / gAccelReference
    Ncg = [x * inv_g for x in ba]
    eye = _struct_to_body(P, "eyepoint")
    pqri = [P["velocities/pi-rad_sec"], P["velocities/qi-rad_sec"], P["velocities/ri-rad_sec"]]
    pqridot = [P["accelerations/pidot-rad_sec2"], P["accelerations/qidot-rad_sec2"], P["accelerations/ridot-rad_sec2"]]
    t1 = _cross(pqridot, eye)
    pa = [ba[i] + t1[i] for i in range(3)]
    t2 = _cross(pqri, _cross(pqri, eye))
    pa = [pa[i] + t2[i] for i in range(3)]
    paN = [x * inv_g for x in pa]

    Tb2l = [[Tl2b[j][i] for j in range(3)] for i in range(3)]
    want = want or (lambda names: True)
    vrp_names = ("position/vrp-gc-latitude_deg", "position/vrp-longitude_deg", "position/vrp-radius-ft")
    neu_names = ("position/from-start-neu-n-ft", "position/from-start-neu-e-ft", "position/from-start-neu-u-ft")
    dist_names = ("position/distance-from-start-lat-mt", "position/distance-from-start-lon-mt",
                  "position/distance-from-start-mag-mt")
    if "_aux/ic_lon" in P and want(dist_names):
        # FGAuxiliary::Get{Longitude,Latitude}RelativePosition / GetDistanceRelativePosition: FGLocation::GetDistanceTo
        # = Geodesic::Inverse(own geodetic lat/lon in degrees, target lat/lon in degrees) * fttom; the target of lon-mt
        # is (own geodetic latitude, IC longitude), of lat-mt (IC geodetic latitude, own longitude), of mag-mt the IC
        from gpufdm import geodesic
        lat, lon = P["position/lat-geod-rad"], P["position/long-gc-rad"]
        ilat, ilon = P["_aux/ic_geod_lat"], P["_aux/ic_lon"]
        n = lat.shape[0]
        cat = torch.cat
        s12, _, _ = geodesic.earth().inverse(
            cat([lat, lat, lat]) * radtodeg, cat([lon, lon, lon]) * radtodeg,
            cat([lat, ilat, ilat]) * radtodeg, cat([ilon, lon, ilon]) * radtodeg)
        d = s12 * fttom
        P["position/distance-from-start-lon-mt"], P["position/distance-from-start-lat-mt"] = d[:n], d[n:2 * n]
        P["position/distance-from-start-mag-mt"] = d[2 * n:]
    if want(vrp_names + neu_names):
        ecef = [P[f"position/ecef-{a}-ft"] for a in "xyz"]
        from gpufdm import inertial
        Lv = JM.location(ecef, inertial.ELLIPSE)
        if "metrics/visualrefpoint-x-in" in P and want(vrp_names):    # vLocationVRP = LocalToLocation(Tb2l · VRPBody)
            vrp = JM.add(JM.mv(Lv["Tl2ec"], _mv(Tb2l, _struct_to_body(P, "visualrefpoint"))), ecef)
            V = JM.location(vrp, inertial.ELLIPSE)
            P["position/vrp-gc-latitude_deg"] = V["lat"] * radtodeg
            P["position/vrp-longitude_deg"] = V["lon"] * radtodeg
            P["position/vrp-radius-ft"] = V["radius"]
        if "_aux/neu0[0]" in P and want(neu_names):               # GetNEUPositionFromStart: Tec2l·(r − r0), up = −down
            T0 = [[P[f"_aux/neu_Tec2l[{i},{j}]"] for j in range(3)] for i in range(3)]
            d = [ecef[k] - P[f"_aux/neu0[{k}]"] for k in range(3)]
            neu = JM.mv(T0, d)
            P["position/from-start-neu-n-ft"], P["position/from-start-neu-e-ft"] = neu[0], neu[1]
            P["position/from-start-neu-u-ft"] = neu[2] * -1.0
    span = P["metrics/bw-ft"]
    agl = P["position/h-agl-ft"]
    vMac = _mv(Tb2l, _struct_to_body(P, "aero-rp"))

    out = {
        "velocities/vt-fps": Vt, "velocities/vtrue-fps": Vt, "velocities/vtrue-kts": Vt * fpstokts,
        "aero/alpha-rad": alpha, "aero/beta-rad": beta, "aero/mag-beta-rad": beta.abs(),
        "aero/alpha-deg": alpha * radtodeg, "aero/beta-deg": beta * radtodeg, "aero/mag-beta-deg": beta.abs() * radtodeg,
        "aero/alphadot-rad_sec": adot, "aero/betadot-rad_sec": bdot,
        "aero/alphadot-deg_sec": adot * radtodeg, "aero/betadot-deg_sec": bdot * radtodeg,
        "aero/Re": Re, "aero/qbar-psf": qbar, "aero/qbarUW-psf": densityD2 * mUW, "aero/qbarUV-psf": densityD2 * (U2 + V2),
        "velocities/mach": Mach, "velocities/machU": MachU, "velocities/vg-fps": Vground,
        "flight-path/psi-gt-rad": psigt, "flight-path/gamma-rad": gamma, "flight-path/gamma-deg": gamma * radtodeg,
        "propulsion/tat-r": tat, "propulsion/tat-c": JM.div(tat - 491.67, 1.8), "propulsion/pt-lbs_sqft": pt,
        "velocities/vc-fps": vcas, "velocities/vc-kts": vcas * fpstokts,
        "velocities/ve-fps": veas, "velocities/ve-kts": veas * fpstokts,
        "accelerations/Nx": Ncg[0], "accelerations/Ny": Ncg[1], "accelerations/Nz": -Ncg[2],
        "accelerations/a-pilot-x-ft_sec2": pa[0], "accelerations/a-pilot-y-ft_sec2": pa[1],
        "accelerations/a-pilot-z-ft_sec2": pa[2],
        "accelerations/n-pilot-x-norm": paN[0], "accelerations/n-pilot-y-norm": paN[1],
        "accelerations/n-pilot-z-norm": paN[2],
        "aero/h_b-cg-ft": agl / span, "aero/h_b-mac-ft": (agl - vMac[2]) / span,
        "forces/load-factor": P["forces/fwz-aero-lbs"] / (P["inertia/mass-slugs"] * slugtolb),
    }
    for i in range(3):          # wind↔body DCMs (FGAuxiliary::GetTw2b / GetTb2w; FGAerodynamics needs Tb2w)
        for j in range(3):
            out[f"_aux/Tw2b[{i},{j}]"] = Tw2b[i][j] if torch.is_tensor(Tw2b[i][j]) else zero
            out[f"_aux/Tb2w[{i},{j}]"] = Tb2w[i][j] if torch.is_tensor(Tb2w[i][j]) else zero
    P.update(out)
