"""FGPropagate::Run (JSBSim 1.3.1), batched: integrate the state one frame, then rebuild every frame transform.

Integrators at their 1.3.1 defaults (FGPropagate::InitModel):
    attitude quaternion (ECI)   rectangular Euler, then Normalize()
    body rates pqr_i            rectangular Euler           (derivative: in.vPQRidot, previous frame's FGAccelerations)
    inertial position           Adams-Bashforth 3           (derivative: the inertial velocity itself, 3-deep history)
    inertial velocity           Adams-Bashforth 2           (derivative: in.vUVWidot, 2-deep history)
Order as in the C++: quaternion, pqr_i, position (with the *old* velocity), velocity; then epa += Ω dt, ECEF location,
local/body matrices, uvw, pqr, quaternion derivative (new q, new pqr_i), local quaternion (Tl2b.GetQuaternion) and
Euler angles from it, NED velocity.

State (in P; everything the next step needs):
    _prop/q[0..3]           qAttitudeECI
    _prop/qdot[0..3]        vQtrndot (computed at the end of the previous step)
    velocities/{pi,qi,ri}-rad_sec, position/eci-{x,y,z}-ft, velocities/eci-{x,y,z}-fps, position/epa-rad
    _prop/vel_h1[i], _prop/vel_h2[i]   inertial velocity one and two steps back (AB3 history)
    _prop/acc_h1[i]                    vUVWidot one step back (AB2 history)
    accelerations/{p,q,r}idot-rad_sec2, accelerations/{u,v,w}idot-ft_sec2 (inputs, from the previous frame)
Writes the position/, attitude/, velocities/ properties FGPropagate ties, Tl2b[i,j] (FGAuxiliary's layout) and
_prop/{Ti2b, Tec2b, Tec2i, Tl2i}[i,j] for FGAccelerations.
"""
import math

import torch

from gpufdm import inertial
from gpufdm import jsbmath as JM

radtodeg = 180. / math.pi
DT = 1.0 / 60.0


def _vec(P, fmt):
    return [P[fmt.format(i=i, a=a)] for i, a in enumerate("xyz")]


def _put_M(P, key, M):
    for i in range(3):
        for j in range(3):
            P[f"{key}[{i},{j}]"] = M[i][j]


ORBITAL = ("orbital/specific-angular-momentum-ft2_sec", "orbital/inclination-deg", "orbital/right-ascension-deg",
           "orbital/argument-of-perigee-deg", "orbital/eccentricity", "orbital/true-anomaly-deg",
           "orbital/apoapsis-radius-ft", "orbital/periapsis-radius-ft", "orbital/period-sec")


def _orbital(P, R0, V):
    """FGPropagate::ComputeOrbitalParameters (inertial position R0 and velocity V, ft and ft/s)."""
    GM = inertial.GM
    H = JM.cross(R0, V)                                                    # R * v
    h = JM.mag(H)
    incl = torch.acos(H[2] / h) * radtodeg
    z = torch.zeros_like(h)
    o = torch.ones_like(h)
    inclined = incl.abs() > 1e-8
    N = JM.cross([z, z, o], H)                                             # Z * angularMomentum
    raan = torch.where(inclined, torch.atan2(N[1], N[0]) * radtodeg, z)
    nm = JM.mag(N)
    inv_n = torch.where(nm != 0.0, 1.0 / torch.where(nm != 0.0, nm, o), o)
    N = [torch.where(inclined, c * inv_n, d) for c, d in zip(N, (o, z, z))]
    rm = JM.mag(R0)
    inv_r = torch.where(rm != 0.0, 1.0 / torch.where(rm != 0.0, rm, o), o)
    R = [c * inv_r for c in R0]
    vr = JM.dot(R, V)
    vxh = JM.cross(V, H)
    e = [c * (1.0 / GM) - r for c, r in zip(vxh, R)]                      # v*L/GM - R  (/ = * 1/GM)
    ecc = JM.mag(e)
    eccentric = ecc > 1e-8
    inv_e = 1.0 / torch.where(eccentric, ecc, o)
    e = [torch.where(eccentric, c * inv_e, d) for c, d in zip(e, (o, z, z))]
    argp = torch.acos(JM.dot(N, e)) * radtodeg
    argp = torch.where(e[2] < 0, 360. - argp, argp)
    argp = torch.where(eccentric & inclined, argp, z)
    ta = torch.acos(torch.clamp(JM.dot(e, R), -1.0, 1.0)) * radtodeg
    ta = torch.where(vr < 0.0, 360. - ta, ta)
    apo = h * h / (GM * (1 - ecc))
    peri = h * h / (GM * (1 + ecc))
    semimajor = 0.5 * (apo + peri)
    period = torch.where(ecc < 1.0, 2. * math.pi * torch.pow(semimajor, 1.5) / math.sqrt(GM), z)
    P["orbital/specific-angular-momentum-ft2_sec"] = h
    P["orbital/inclination-deg"] = incl
    P["orbital/right-ascension-deg"] = raan
    P["orbital/argument-of-perigee-deg"] = argp
    P["orbital/eccentricity"] = ecc
    P["orbital/true-anomaly-deg"] = ta
    P["orbital/apoapsis-radius-ft"] = apo
    P["orbital/periapsis-radius-ft"] = peri
    P["orbital/period-sec"] = period


def step(P, dt=DT, integrate=True, want=None):
    """integrate=False: FGFDMExec::IntegrationSuspended() (dt = 0, as in RunIC) — Integrate() is skipped entirely
    (no state change, no Normalize(), no history push); everything after it (frames, uvw, pqr, qdot, ...) still runs."""
    q = [P[f"_prop/q[{i}]"] for i in range(4)]
    qdot = [P[f"_prop/qdot[{i}]"] for i in range(4)]
    pqri = [P["velocities/pi-rad_sec"], P["velocities/qi-rad_sec"], P["velocities/ri-rad_sec"]]
    ri = _vec(P, "position/eci-{a}-ft")
    vi = _vec(P, "velocities/eci-{a}-fps")
    vh1, vh2 = _vec(P, "_prop/vel_h1[{i}]"), _vec(P, "_prop/vel_h2[{i}]")
    ah1 = _vec(P, "_prop/acc_h1[{i}]")
    pqridot = [P["accelerations/pidot-rad_sec2"], P["accelerations/qidot-rad_sec2"], P["accelerations/ridot-rad_sec2"]]
    uvwidot = [P["accelerations/uidot-ft_sec2"], P["accelerations/vidot-ft_sec2"], P["accelerations/widot-ft_sec2"]]
    Om = inertial.omega_planet(q[0])

    if integrate:
        # Integrate(...) in the C++ order
        q = JM.quat_normalize([q[k] + dt * qdot[k] for k in range(4)])            # rect Euler + Normalize
        pqri = [pqri[k] + dt * pqridot[k] for k in range(3)]                        # rect Euler
        c3 = (1 / 12.0) * dt
        ri = [ri[k] + c3 * ((23.0 * vi[k] - 16.0 * vh1[k]) + 5.0 * vh2[k]) for k in range(3)]   # AB3
        new_vh1, new_vh2 = vi, vh1
        vi_new = [vi[k] + dt * (1.5 * uvwidot[k] - 0.5 * ah1[k]) for k in range(3)]             # AB2
        new_ah1 = uvwidot
        vi = vi_new
    else:
        new_vh1, new_vh2, new_ah1 = vh1, vh2, ah1

    epa = P["position/epa-rad"] + Om[2] * dt
    ce, se = torch.cos(epa), torch.sin(epa)
    zero, one = torch.zeros_like(ce), torch.ones_like(ce)
    Ti2ec = [[ce, se, zero], [-se, ce, zero], [zero, zero, one]]
    Tec2i = JM.tr(Ti2ec)
    loc_v = JM.mv(Ti2ec, ri)
    L = JM.location(loc_v, inertial.ELLIPSE)

    # UpdateLocationMatrices / UpdateBodyMatrices
    Tl2ec = L["Tl2ec"]
    Tec2l = JM.tr(Tl2ec)
    Ti2l = JM.mm(Tec2l, Ti2ec)
    Tl2i = JM.tr(Ti2l)
    Ti2b = JM.quat_T(q)
    Tb2i = JM.tr(Ti2b)
    Tl2b = JM.mm(Ti2b, Tl2i)
    Tb2l = JM.tr(Tl2b)
    Tec2b = JM.mm(Ti2b, Tec2i)
    Tb2ec = JM.tr(Tec2b)

    uvw = JM.mv(Ti2b, JM.sub(vi, JM.cross(Om, ri)))                           # CalculateUVW
    pqr = JM.sub(pqri, JM.mv(Ti2b, Om))
    qdot = JM.quat_qdot(q, pqri)                                                # CalculateQuatdot
    qloc = JM.mat_to_quat(Tl2b)                                                 # qAttitudeLocal
    Tloc = JM.quat_T(qloc)
    eul = JM.euler(Tloc)
    vned = JM.mv(Tb2l, uvw)

    # ---- write back ----
    for k in range(4):
        P[f"_prop/q[{k}]"], P[f"_prop/qdot[{k}]"] = q[k], qdot[k]
    for k, a in enumerate("xyz"):
        P[f"position/eci-{a}-ft"] = ri[k]
        P[f"velocities/eci-{a}-fps"] = vi[k]
        P[f"position/ecef-{a}-ft"] = loc_v[k]
        P[f"_prop/vel_h1[{k}]"], P[f"_prop/vel_h2[{k}]"] = new_vh1[k], new_vh2[k]
        P[f"_prop/acc_h1[{k}]"] = new_ah1[k]
    P["position/epa-rad"] = epa
    for k, a in enumerate("pqr"):
        P[f"velocities/{a}i-rad_sec"] = pqri[k]
        P[f"velocities/{a}-rad_sec"] = pqr[k]
    for k, a in enumerate("uvw"):
        P[f"velocities/{a}-fps"] = uvw[k]
    for k, a in enumerate(("north", "east", "down")):
        P[f"velocities/v-{a}-fps"] = vned[k]
    P["velocities/h-dot-fps"] = -vned[2]
    ecef_vel = JM.mv(Tb2ec, uvw)                                                # FGPropagate::GetECEFVelocity
    for k, a in enumerate("xyz"):
        P[f"velocities/ecef-{a}-fps"] = ecef_vel[k]
    for k, a in enumerate(("phi", "theta", "psi")):
        P[f"attitude/{a}-rad"] = eul[k]
        P[f"attitude/{a}-deg"] = eul[k] * radtodeg
    P["attitude/roll-rad"], P["attitude/pitch-rad"], P["attitude/heading-true-rad"] = eul
    P["_prop/sin-theta"] = -Tloc[0][2]            # FGQuaternion::GetSinEuler(eTht) is -mT(1,3), not sin(theta)
    E = inertial.ELLIPSE
    P["position/radius-to-vehicle-ft"] = L["radius"]
    P["position/lat-gc-rad"], P["position/long-gc-rad"] = L["lat"], L["lon"]
    P["position/lat-gc-deg"], P["position/long-gc-deg"] = L["lat"] * radtodeg, L["lon"] * radtodeg
    P["position/lat-geod-rad"], P["position/lat-geod-deg"] = L["geod_lat"], L["geod_lat"] * radtodeg
    P["position/geod-alt-ft"] = L["geod_alt"]
    P["position/h-sl-ft"] = L["radius"] - JM.sea_level_radius(L["lat"], E)
    P["position/h-sl-meters"] = P["position/h-sl-ft"] * 0.3048
    P["position/h-agl-ft"] = inertial.altitude_agl(L)
    want = want or (lambda names: True)        # want(names): compute these diagnostic properties (see fdm.FDM)
    # tied getters that compute from the state on read
    if want(("velocities/eci-velocity-mag-fps", "velocities/ned-velocity-mag-fps", "position/geod-alt-km",
             "position/h-agl-km", "inertial/sea-level-radius_ft")):
        P["velocities/eci-velocity-mag-fps"] = JM.mag(vi)                         # GetInertialVelocityMagnitude
        P["velocities/ned-velocity-mag-fps"] = JM.mag(uvw)                        # GetNEDVelocityMagnitude (|vUVW|)
        P["position/geod-alt-km"] = L["geod_alt"] * 0.0003048
        P["position/h-agl-km"] = P["position/h-agl-ft"] * 0.0003048
        P["inertial/sea-level-radius_ft"] = JM.sea_level_radius(L["lat"], E)      # FGInertial in.Position
    if want(("position/terrain-elevation-asl-ft", "metrics/terrain-radius")):
        # GetTerrainElevation / GetLocalTerrainRadius: FGDefaultGroundCallback's contact point
        # (SetPositionGeodetic(lon, geodetic lat, terrain elevation)) read back through FGLocation
        slat, clat = torch.sin(L["geod_lat"]), torch.cos(L["geod_lat"])
        RN = JM.rdiv(E.a, torch.sqrt(1.0 - E.e2 * slat * slat))
        h = inertial.TERRAIN_ELEVATION
        contact = [(RN + h) * clat * torch.cos(L["lon"]), (RN + h) * clat * torch.sin(L["lon"]), ((1 - E.e2) * RN + h) * slat]
        C = JM.location(contact, E)
        P["position/terrain-elevation-asl-ft"] = C["geod_alt"]
        P["metrics/terrain-radius"] = C["radius"]
    if want(ORBITAL):
        _orbital(P, ri, vi)
    _put_M(P, "Tl2b", Tl2b)
    _put_M(P, "_prop/Ti2b", Ti2b)
    _put_M(P, "_prop/Tec2b", Tec2b)
    _put_M(P, "_prop/Tec2i", Tec2i)
    _put_M(P, "_prop/Tl2i", Tl2i)
