"""FGInitialCondition driven by the reset sequence in golden/driver.py, then FGPropagate::SetInitialState (JSBSim 1.3.1), batched.

golden/driver.py writes, in this order:
    ic/lat-gc-deg, ic/long-gc-deg, ic/h-sl-ft, ic/vc-kts, ic/psi-true-deg, ic/theta-deg (0), ic/phi-deg (0)
Each write is a setter with side effects (models/initialization/FGInitialCondition.cpp); they are replayed here one by
one with the C++ operation order, because the order matters at the ulp level:
  - SetVcalibratedKtsIC resolves vc → Mach (compressible, via the atmosphere at the IC altitude) → true airspeed,
    with the aircraft still at zero attitude;
  - each Euler setter rebuilds the quaternion from Euler angles and rotates the NED velocity with it; the airspeed
    vector that comes back through the new Tl2b is not exactly the old one, and the difference stays in the IC as a
    "wind" (GetWindNEDFpsIC = Tb2l·Tw2b·(vt,0,0) − vUVW_NED). That is the ~1e-13 fps steady wind seen in the golden
    runs with a heading, and FGAuxiliary subtracts it forever after.
Then FGFDMExec::Initialize → FGPropagate::SetInitialState(IC), FGWinds::SetWindNED(IC wind).

State after this matches what JSBSim holds before the first FGFDMExec::Run() inside RunIC.
"""
import math

import torch

from gpufdm import atmosphere as ATM
from gpufdm import auxiliary as AUX
from gpufdm import inertial
from gpufdm import jsbmath as JM

degtorad = math.pi / 180.
ktstofps = 1852. / (3600 * 0.3048)
E = inertial.ELLIPSE


_ATMS = {}


def _atm(like):
    if like.device not in _ATMS:
        _ATMS[like.device] = ATM.Atmosphere(like.device)
    return _ATMS[like.device]


def quat_from_euler(phi, tht, psi):
    """FGQuaternion::InitializeFromEulerAngles (then Normalize)."""
    thtd2, psid2, phid2 = 0.5 * tht, 0.5 * psi, 0.5 * phi
    St, Sp, Sf = torch.sin(thtd2), torch.sin(psid2), torch.sin(phid2)
    Ct, Cp, Cf = torch.cos(thtd2), torch.cos(psid2), torch.cos(phid2)
    CfCt, CfSt, SfSt, SfCt = Cf * Ct, Cf * St, Sf * St, Sf * Ct
    q = [CfCt * Cp + SfSt * Sp, SfCt * Cp - CfSt * Sp, CfSt * Cp + SfCt * Sp, CfCt * Sp - SfSt * Cp]
    return JM.quat_normalize(q)


class _Loc:
    """FGLocation with the ellipse set, mutable ECEF vector."""

    def __init__(self, v):
        self.v = v

    def derived(self):
        return JM.location(self.v, E)

    def radius(self):
        return JM.mag(self.v)

    def sea_level_radius(self):
        return JM.sea_level_radius(self.derived()["lat"], E)

    def set_latitude(self, lat):                       # FGLocation::SetLatitude (r != 0, rtmp != 0 here)
        r = JM.mag(self.v)
        rtmp = torch.sqrt(self.v[0] * self.v[0] + self.v[1] * self.v[1])
        fac = r / rtmp * torch.cos(lat)
        self.v = [self.v[0] * fac, self.v[1] * fac, r * torch.sin(lat)]

    def set_longitude(self, lon):                      # FGLocation::SetLongitude
        rtmp = torch.sqrt(self.v[0] * self.v[0] + self.v[1] * self.v[1])
        self.v = [rtmp * torch.cos(lon), rtmp * torch.sin(lon), self.v[2]]

    def set_radius(self, radius):                      # FGLocation::SetRadius (rold != 0)
        s = radius / JM.mag(self.v)
        self.v = [x * s for x in self.v]


def mach_from_vcalibrated(vcas, pressure):
    """FGAuxiliary::MachFromVcalibrated."""
    p_sl = torch.full_like(vcas, AUX.StdDaySLpressure)
    qc = AUX.pitot_total_pressure(JM.div(vcas, AUX.StdDaySLsoundspeed), p_sl) - AUX.StdDaySLpressure
    return AUX.mach_from_impact_pressure(qc, pressure)


class InitialCondition:
    def __init__(self, like):
        z, o = torch.zeros_like(like), torch.ones_like(like)
        self.z, self.o = z, o
        # InitializeIC: position.SetPositionGeodetic(0, 0, 0) → (RN + 0)·1·cos 0, ..., RN = a / sqrt(1 − e2·0·0)
        RN = E.a / math.sqrt(1.0 - E.e2 * 0.0 * 0.0)
        self.pos = _Loc([o * ((RN + 0.0) * 1.0 * 1.0), o * ((RN + 0.0) * 1.0 * 0.0), o * (((1 - E.e2) * RN + 0.0) * 0.0)])
        self.q = quat_from_euler(z, z, z)
        self.uvw_ned = [z, z, z]
        self.vt = z
        self.Tw2b = [[o, z, z], [z, o, z], [z, z, o]]
        self.last_speed = "setvt"

    # ---- helpers ------------------------------------------------------------------------
    def alt_asl(self):
        return self.pos.radius() - self.pos.sea_level_radius()

    def vt_ned(self):
        """Tb2l * Tw2b * (vt, 0, 0) — the matrix product first (left-associative), then the vector."""
        Tb2l = JM.tr(JM.quat_T(self.q))
        return JM.mv(JM.mm(Tb2l, self.Tw2b), [self.vt, self.z, self.z])

    def calc_aero_angles(self, vt_ned):
        Tl2b = JM.quat_T(self.q)
        ua, va, wa = JM.mv(Tl2b, vt_ned)
        uwa = torch.sqrt(ua * ua + wa * wa)
        z, o = self.z, self.o
        calpha = torch.where(uwa != 0, ua / uwa, o)
        salpha = torch.where(uwa != 0, wa / uwa, z)
        cbeta = torch.where(self.vt != 0, uwa / self.vt, o)
        sbeta = torch.where(self.vt != 0, va / self.vt, z)
        self.Tw2b = [[calpha * cbeta, -calpha * sbeta, -salpha], [sbeta, cbeta, z], [salpha * cbeta, -salpha * sbeta, calpha]]

    # ---- setters (in the order golden/driver.py calls them) ---------------------------
    def set_altitude_asl(self, alt):
        """SetAltitudeASLFtIC with lastLatitudeSet = setgeoc. The speed re-resolution (lastSpeedSet setvc) uses the
        GEODETIC altitude after the move — as 1.3.1 does (altitudeASL = position.GetGeodAltitude())."""
        vc0 = None
        if self.last_speed == "setvc":
            a0 = self.alt_asl()
            p0 = _atm(a0).pressure(a0)
            T0 = _atm(a0).temperature(a0)
            ss0 = torch.sqrt(ATM.SHRatio * ATM.Reng * T0)
            vc0 = AUX.StdDaySLsoundspeed * AUX.mach_from_impact_pressure(
                AUX.pitot_total_pressure(self.vt / ss0, p0) - p0, torch.full_like(p0, AUX.StdDaySLpressure))
        self.pos.set_radius(self.pos.sea_level_radius() + alt)
        if vc0 is not None:
            h = self.pos.derived()["geod_alt"]
            atm = _atm(h)
            mach0 = mach_from_vcalibrated(vc0, atm.pressure(h))
            self.set_vtrue(mach0 * torch.sqrt(ATM.SHRatio * ATM.Reng * atm.temperature(h)))
            self.last_speed = "setvc"

    def set_latitude(self, lat):
        alt = self.alt_asl()
        self.pos.set_latitude(lat)
        self.set_altitude_asl(alt)

    def set_longitude(self, lon):
        self.pos.set_longitude(lon)

    def set_vtrue(self, vtrue):
        vt_ned = self.vt_ned()
        wind = JM.sub(vt_ned, self.uvw_ned)
        Tb2l = JM.tr(JM.quat_T(self.q))
        scaled = [x * (vtrue / self.vt) for x in vt_ned]
        fresh = JM.mv(JM.mm(Tb2l, self.Tw2b), [vtrue, self.z, self.z])
        vt_ned = [torch.where(self.vt > 0.1, s, f) for s, f in zip(scaled, fresh)]
        self.vt = vtrue
        self.uvw_ned = JM.sub(vt_ned, wind)
        self.calc_aero_angles(vt_ned)
        self.last_speed = "setvt"

    def set_vcalibrated_kts(self, vcas):
        h = self.alt_asl()
        atm = _atm(h)
        mach = mach_from_vcalibrated(vcas.abs() * ktstofps, atm.pressure(h))
        ss = torch.sqrt(ATM.SHRatio * ATM.Reng * atm.temperature(h))
        self.set_vtrue(mach * ss)
        self.last_speed = "setvc"

    def set_euler(self, idx, angle):
        """SetEulerAngleRadIC(idx, angle)."""
        Tl2b = JM.quat_T(self.q)
        vt_ned = self.vt_ned()
        wind = JM.sub(vt_ned, self.uvw_ned)
        uvw_body = JM.mv(Tl2b, self.uvw_ned)
        eul = JM.euler(Tl2b)
        eul[idx] = angle
        self.q = quat_from_euler(*eul)
        # lastSpeedSet is setvc here (not setned / setvg) → rotate the body velocity into the new NED frame
        self.uvw_ned = JM.mv(JM.tr(JM.quat_T(self.q)), uvw_body)
        vt_ned = JM.add(self.uvw_ned, wind)
        self.vt = JM.mag(vt_ned)
        self.calc_aero_angles(vt_ned)

    def wind_ned(self):
        return JM.sub(self.vt_ned(), self.uvw_ned)

    def uvw_body(self):
        return JM.mv(JM.quat_T(self.q), self.uvw_ned)


def resolve(ic):
    """ic: [n, 5] (lat_gc_deg, lon_deg, alt_ft, psi_deg, vc_kts) → InitialCondition after the driver's 7 writes."""
    lat, lon, alt, psi, vc = (ic[:, i].to(torch.float64) for i in range(5))
    I = InitialCondition(lat)
    I.set_latitude(lat * degtorad)
    I.set_longitude(lon * degtorad)
    I.set_altitude_asl(alt)
    I.set_vcalibrated_kts(vc)
    I.set_euler(2, psi * degtorad)
    I.set_euler(1, 0.0 * degtorad + I.z)
    I.set_euler(0, 0.0 * degtorad + I.z)
    return I


def set_initial_state(I, P):
    """FGPropagate::SetInitialState(IC) + FGWinds::SetWindNED(IC wind), into P (propagate's state layout)."""
    z, o = I.z, I.o
    epa = z.clone()                                               # GetEarthPositionAngleIC() == 0
    ce, se = torch.cos(epa), torch.sin(epa)
    Ti2ec = [[ce, se, z], [-se, ce, z], [z, z, o]]
    Tec2i = JM.tr(Ti2ec)
    loc = I.pos.v
    ri = JM.mv(Tec2i, loc)
    L = JM.location(loc, E)
    Tec2l = JM.tr(L["Tl2ec"])
    Ti2l = JM.mm(Tec2l, Ti2ec)
    q_eci = JM.quat_mul(JM.mat_to_quat(Ti2l), I.q)                # Ti2l.GetQuaternion() * qAttitudeLocal
    Ti2b = JM.quat_T(q_eci)
    Tb2i = JM.tr(Ti2b)
    uvw = I.uvw_body()
    Om = inertial.omega_planet(z)
    pqr = [z, z, z]
    pqri = JM.add(pqr, JM.mv(Ti2b, Om))
    vi = JM.add(JM.mv(Tb2i, uvw), JM.cross(Om, ri))              # CalculateInertialVelocity
    qdot = JM.quat_qdot(q_eci, pqri)
    for k in range(4):
        P[f"_prop/q[{k}]"], P[f"_prop/qdot[{k}]"] = q_eci[k], qdot[k]
    for k, a in enumerate("xyz"):
        P[f"position/eci-{a}-ft"], P[f"velocities/eci-{a}-fps"] = ri[k], vi[k]
        P[f"_prop/vel_h1[{k}]"] = P[f"_prop/vel_h2[{k}]"] = z.clone()
        P[f"_prop/acc_h1[{k}]"] = z.clone()
    for k, a in enumerate("pqr"):
        P[f"velocities/{a}i-rad_sec"] = pqri[k]
    P["position/epa-rad"] = epa
    # FGAuxiliary::SetInitialState: the NEU origin is the IC position moved to 0 ft geodetic altitude
    slat, clat = torch.sin(L["geod_lat"]), torch.cos(L["geod_lat"])
    RN = JM.rdiv(E.a, torch.sqrt(1.0 - E.e2 * slat * slat))
    start = [(RN + 0.0) * clat * torch.cos(L["lon"]), (RN + 0.0) * clat * torch.sin(L["lon"]), ((1 - E.e2) * RN + 0.0) * slat]
    S = JM.location(start, E)
    P["_aux/ic_lon"], P["_aux/ic_geod_lat"] = L["lon"], L["geod_lat"]     # FGInitialCondition::GetLongitudeRadIC / GetGeodLatitudeRadIC
    for k in range(3):
        P[f"_aux/neu0[{k}]"] = start[k]
        for j in range(3):
            P[f"_aux/neu_Tec2l[{k},{j}]"] = S["Tl2ec"][j][k]
    w = I.wind_ned()
    for k, a in enumerate(("north", "east", "down")):
        P[f"atmosphere/total-wind-{a}-fps"] = w[k]
    return P
