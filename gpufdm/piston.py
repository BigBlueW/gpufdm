"""FGPiston + FGPropeller (JSBSim 1.3.1), batched; the engine/thruster pair of a propeller aircraft.

    th = Propeller(thruster_el, propeller_doc, i, device)     # <thruster> element, its <propeller> document
    eng = Piston(engine_doc, i, th, device)                    # <piston_engine>
    eng.calculate(P, dt)                                       # FGPiston::Calculate (it runs Thruster->Calculate)
    th.forces(P, thrust)                                       # FGForce::GetBodyForces: body force and moment about the CG

FGPiston::Calculate order: inputs, pre-functions, RPM from the propeller (× gear ratio), doEngineStartup,
doBoostControl (supercharged engines), doMAP, doAirFlow, doFuelFlow, doEnginePower (the engine stops below 0.125 hp),
doEGT, doCHT, doOilTemperature, doOilPressure, the propeller's advance and feather inputs, Thruster->Calculate(power),
post-functions. The engine state (running, starter, magnetos, boost speed, manifold pressure ...) lives per batch row.

FGPropeller::Calculate: the local air velocity at the hub (aero velocity + aero rate × lever arm, in the propeller
frame), helical tip Mach, advance ratio J, the power the propeller absorbs (fixed pitch, constant speed with its
pitch governor, manual pitch, feathered), thrust coefficient, thrust, induced velocity, P-factor (a shift of the acting
location of the thrust), torque, gyroscopic moment and the new RPM from the excess torque.

Properties written (engine 0 without [0]): propulsion/engine/{power-hp, map-pa, map-inhg, boost-speed, cht-degF,
oil-temperature-degF, oil-pressure-psi, egt-degF, AFR, boostloss-hp, set-running, thrust-lbs, fuel-flow-rate-pps,
fuel-flow-rate-gph, fuel-used-lbs, x/y/z-position, engine-rpm, propeller-rpm, advance-ratio, blade-angle,
thrust-coefficient, helical-tip-Mach, prop-induced-velocity_fps, propeller-power-ftlbps, propeller-torque-ftlb}.
The tied parameters (friction-hp, bsfc-lbs_hphr, starter-norm, volumetric-efficiency, air-intake-impedance-factor,
ram-air-factor, cooling-factor, boostloss-factor) are read from P every frame, so writing them has JSBSim's effect.
Reverse pitch is driven by a turboprop (gpufdm/turboprop.py). Not ported: gimballed propellers.
"""
import math

import torch

from gpufdm import jsbmath as JM
from gpufdm import probe
from gpufdm import units as U
from gpufdm.propulsion import IN2FT, _num, _t, _triplet, eng_prop, thruster_matrix
from gpufdm.props import indexed
from gpufdm.xmlfn import Function, Table

# FGJSBBase constants (computed the way the C++ constexprs are)
PSFTOPA = 47.88
INHGTOPA = 3386.38
FTTOM = 0.3048
HPTOFTLBSSEC = 550.0
_INCHTOFT = 1.0 / 12.0
_M3TOFT3 = 1.0 / (FTTOM * FTTOM * FTTOM)
IN3TOM3 = _INCHTOFT * _INCHTOFT * _INCHTOFT / _M3TOFT3
MAX_BOOST_SPEEDS = 3

R_AIR = 287.3
CALORIFIC_VALUE_FUEL = 47.3e6
CP_AIR = 1005
CP_FUEL = 1700
STANDARD_PRESSURE = 101320.73


def _long(x, like):
    return torch.full_like(like, x, dtype=torch.long)


def std_pressure_100k(altitude):
    """FGPiston::GetStdPressure100K (psf)."""
    if altitude > 100000.0:
        altitude = 100000.0
    alt = [1.0]
    for _ in range(4):
        alt.append(alt[-1] * altitude)
    coef = (2116.217, -7.648932746E-2, 1.0925498604E-6, -7.1135726027E-12, 1.7470331356E-17)
    press = 0.0
    for c, a in zip(coef, alt):
        press += c * a
    return press


class InternalTable:
    """FGTable of an engine/propeller <table type="internal"> (or a built-in default): 1D (x y pairs) or 2D (a header
    row of column keys, then rows), the dimension inferred from the data lines like FGTable.cpp InferLeafDimension."""

    def __init__(self, el=None, device=None, pairs=None):
        if pairs is not None:
            lines = [list(p) for p in pairs]
        else:
            assert el.find("independentVar") is None, "propeller/engine tables with independentVar not ported"
            text = el.find("tableData").text
            lines = [[float(x) for x in ln.split()] for ln in text.strip().splitlines() if ln.strip()]
        d = lambda v: torch.tensor(v, dtype=torch.float64, device=device)
        first = len(lines[0])
        self.two_d = len(lines) > 1 and len(lines[1]) == first + 1
        if self.two_d:
            self.cols = d(lines[0])
            self.rows = d([ln[0] for ln in lines[1:]])
            self.data = d([ln[1:] for ln in lines[1:]])
        else:
            assert all(len(ln) == 2 for ln in lines), "1D table lines need two numbers"
            self.x, self.y = d([ln[0] for ln in lines]), d([ln[1] for ln in lines])

    def get(self, rkey, ckey=None):
        if not self.two_d:
            return Table._eval1(self.x, self.y, rkey)
        return Table._eval2(self.rows, self.cols, self.data, rkey, ckey)


_COMBUSTION = [(0.00, 0.980), (0.90, 0.980), (1.00, 0.970), (1.05, 0.950), (1.10, 0.900), (1.15, 0.850),
               (1.20, 0.790), (1.30, 0.700), (1.40, 0.630), (1.50, 0.570), (1.60, 0.525), (2.00, 0.345)]
_MIXTURE = [(0.05000, 0.00000), (0.05137, 0.00862), (0.05179, 0.21552), (0.05430, 0.48276), (0.05842, 0.70690),
            (0.06312, 0.83621), (0.06942, 0.93103), (0.07786, 1.00000), (0.08845, 1.00000), (0.09270, 0.98276),
            (0.10120, 0.93103), (0.11455, 0.72414), (0.12158, 0.45690), (0.12435, 0.23276), (0.12500, 0.00000)]


def _dt_like(x, like):
    return torch.full_like(like, float(x))


# ----------------------------------------------------------------------------------------------------------- propeller
class Propeller:
    """FGPropeller + FGThruster + FGForce (custom transform from <orient>)."""
    STATE = ("rpm", "pitch", "vinduced", "act_y", "act_z", "thrust", "J", "ct", "tip_mach", "power_req", "tq",
             "mn0", "mn1", "mn2", "const_speed")

    def __init__(self, thruster_el, doc, i, device=None):
        assert doc.tag == "propeller", f"thruster <{doc.tag}> not ported here"
        self.i = i
        e = doc
        self.loc = _triplet(thruster_el.find("location"))
        self.mT, _ = thruster_matrix(thruster_el)
        self.mTt = JM.tr(self.mT)
        assert e.find("ixx") is not None, "propeller without <ixx>"
        self.ixx = max(_num(e, "ixx", None, "SLUG*FT2"), 1e-06)
        self.diameter = max(_num(e, "diameter", None, "FT"), 0.001)
        self.sense_multiplier = 1.0
        if e.get("version") is not None and float(e.get("version")) > 1.0:
            self.sense_multiplier = -1.0
        self.gear_ratio = max(_num(e, "gearratio", 1.0), 0.001)
        self.min_pitch = _num(e, "minpitch", 0.0)
        self.max_pitch = _num(e, "maxpitch", 0.0)
        self.min_rpm = _num(e, "minrpm", 0.0)
        self.max_rpm = _num(e, "maxrpm", 0.0)
        self.reverse_pitch = _num(e, "reversepitch", 0.0)
        self.const_speed0 = 0
        if e.find("maxrpm") is not None:
            self.const_speed0 = 1
        if e.find("constspeed") is not None:
            self.const_speed0 = int(_num(e, "constspeed", 0))
        tabs = {t.get("name"): InternalTable(t, device) for t in e.findall("table")}
        assert "C_THRUST" in tabs and "C_POWER" in tabs, "propeller needs C_THRUST and C_POWER"
        self.c_thrust, self.c_power = tabs["C_THRUST"], tabs["C_POWER"]
        self.ct_mach, self.cp_mach = tabs.get("CT_MACH"), tabs.get("CP_MACH")
        self.sense = 1.0
        s = thruster_el.find("sense")
        if s is not None:
            self.sense = 1.0 if float(s.text) >= 0.0 else -1.0
        self.p_factor = 0.0
        pf = thruster_el.find("p_factor")
        if pf is not None:
            self.p_factor = float(pf.text)
        assert self.p_factor >= 0, "P-Factor value in propeller configuration file must be greater than zero"
        self.ct_factor = _num(e, "ct_factor", 1.0)
        self.cp_factor = _num(e, "cp_factor", 1.0)
        self.d4 = self.diameter * self.diameter * self.diameter * self.diameter
        self.d5 = self.d4 * self.diameter
        self.fixed = self.max_pitch == self.min_pitch
        self.area = 0.25 * self.diameter * self.diameter * math.pi
        self.p = {k: eng_prop(i, k) for k in ("x-position", "y-position", "z-position", "engine-rpm", "propeller-rpm",
                                              "advance-ratio", "blade-angle", "thrust-coefficient", "helical-tip-Mach",
                                              "constant-speed-mode", "prop-induced-velocity_fps",
                                              "propeller-power-ftlbps", "propeller-torque-ftlb", "propeller-sense",
                                              "thrust-lbs")}
        self.advance = None
        self.feather = None
        self.reversed = None                 # set by a turboprop every Calculate (FGPropeller::SetReverse / SetReverseCoef)
        self.reverse_coef = None

    # -------------------------------------------------------------- state
    def state_refs(self):
        return [(self, a) for a in Propeller.STATE]

    def reset_to_ic(self, like):
        """FGThruster::ResetToIC (thrust 0, acting location = reference location) + FGPropeller (induced velocity 0);
        a freshly loaded propeller: RPM 0 (FGPiston::ResetToIC), pitch = MinPitch, J / Ct / tip Mach / power unset."""
        z = torch.zeros_like(like)
        self.rpm, self.vinduced, self.thrust = z.clone(), z.clone(), z.clone()
        self.pitch = torch.full_like(like, self.min_pitch)
        self.act_y = torch.full_like(like, self.loc[1])
        self.act_z = torch.full_like(like, self.loc[2])
        self.J, self.ct, self.tip_mach, self.power_req, self.tq = z.clone(), z.clone(), z.clone(), z.clone(), z.clone()
        self.mn0, self.mn1, self.mn2 = z.clone(), z.clone(), z.clone()
        self.const_speed = torch.full_like(like, self.const_speed0, dtype=torch.long)

    def set_rpm(self, rpm, like):
        self.rpm = torch.full_like(like, rpm)

    def engine_rpm(self):
        return self.rpm * self.gear_ratio

    def set_prop(self, P, name, v, rows):
        p = self.p
        on = v != 0.0
        if name == p["blade-angle"]:
            self.pitch = torch.where(rows, v, self.pitch)
        elif name == p["constant-speed-mode"]:
            self.const_speed = torch.where(rows, torch.trunc(v).to(torch.long), self.const_speed)
        elif name == p["prop-induced-velocity_fps"]:
            self.vinduced = torch.where(rows, v, self.vinduced)
        elif name == p["y-position"]:
            self.act_y = torch.where(rows, v, self.act_y)
        elif name == p["z-position"]:
            self.act_z = torch.where(rows, v, self.act_z)
        else:
            return False
        return True

    # -------------------------------------------------------------- FGPropeller::GetPowerRequired
    def power_required(self, P, dt):
        like = self.rpm
        rpm = self.rpm
        if self.fixed:
            cpreq = self.c_power.get(self.J)
        else:
            const = self.const_speed != 0
            feathered = self.feather
            rpm_req = self.min_rpm + (self.max_rpm - self.min_rpm) * self.advance
            d_rpm = rpm_req - rpm
            rev = self.reversed if self.reversed is not None else torch.zeros_like(feathered)
            gov = const & ~feathered & ~rev
            rv = const & ~feathered & rev
            pitch = self.pitch
            pitch = torch.where(gov & (rpm > 200.0), pitch - d_rpm * dt, pitch)
            lo, hi = pitch < self.min_pitch, pitch > self.max_pitch
            if probe.ON:
                probe.hit("prop.pitch_min", gov & lo)
                probe.hit("prop.pitch_max", gov & ~lo & hi)
            pitch = torch.where(gov, torch.where(lo, self.min_pitch, torch.where(hi, self.max_pitch, pitch)), pitch)
            if self.reversed is not None:
                # reversed propeller: pitch follows the throttle lever (beta range), limited when RPM exceeds the maximum
                pitch_req = self.min_pitch - (self.min_pitch - self.reverse_pitch) * self.reverse_coef
                pr = torch.where(rpm > 200.0, pitch + JM.div(pitch_req - pitch, 200.0), pitch)
                over = rpm > self.max_rpm
                p2 = pr + JM.div(self.max_rpm - rpm, 50.0)
                p2 = torch.where(p2 < self.reverse_pitch, self.reverse_pitch,
                                 torch.where(p2 > self.max_pitch, self.max_pitch, p2))
                if probe.ON:
                    probe.hit("prop.reversed", rv)
                    probe.hit("prop.reversed_overspeed", rv & over)
                pitch = torch.where(rv, torch.where(over, p2, pr), pitch)
            pitch = torch.where(const & feathered, pitch + JM.div(self.max_pitch - pitch, 300.0), pitch)
            if probe.ON:
                probe.hit("prop.governor_active", gov & (rpm > 200.0))
                probe.hit("prop.governor_low_rpm", gov & ~(rpm > 200.0))
                probe.hit("prop.feathered", const & feathered)
                probe.hit("prop.manual_pitch", ~const)
            self.pitch = pitch
            cpreq = self.c_power.get(self.J, self.pitch)
        cpreq = cpreq * self.cp_factor
        if self.cp_mach is not None:
            cpreq = cpreq * self.cp_mach.get(self.tip_mach)
        rps = JM.div(rpm, 60.0)
        local = torch.where(rps < 0.01, 0.01, rps)
        self.power_req = cpreq * local * local * local * self.d5 * P["atmosphere/rho-slugs_ft3"]
        return self.power_req

    def sync(self, P):
        """The tied properties a flight-control channel or system may have written since the last Calculate (a switch
        whose output is propulsion/engine[i]/blade-angle sets the member Pitch at once): P is the live value, because
        write() publishes the state at the end of every Calculate."""
        p = self.p
        if p["blade-angle"] in P:
            self.pitch = P[p["blade-angle"]]
        if p["constant-speed-mode"] in P:
            self.const_speed = torch.trunc(P[p["constant-speed-mode"]]).to(torch.long)
        if p["prop-induced-velocity_fps"] in P:
            self.vinduced = P[p["prop-induced-velocity_fps"]]
        if p["y-position"] in P:
            self.act_y, self.act_z = P[p["y-position"]], P[p["z-position"]]

    # -------------------------------------------------------------- FGPropeller::Calculate
    def calculate(self, P, dt, power):
        self.sync(P)
        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        like = cg[0]
        dxyz = [IN2FT * (cg[0] - self.loc[0]), IN2FT * (self.loc[1] - cg[1]), IN2FT * (cg[2] - self.loc[2])]
        uvw = [P["velocities/u-aero-fps"], P["velocities/v-aero-fps"], P["velocities/w-aero-fps"]]
        pqr = [P["velocities/p-aero-rad_sec"], P["velocities/q-aero-rad_sec"], P["velocities/r-aero-rad_sec"]]
        cr = JM.cross(pqr, dxyz)
        lv = JM.mv(self.mTt, [uvw[0] + cr[0], uvw[1] + cr[1], uvw[2] + cr[2]])
        vel = lv[0]
        rho = P["atmosphere/rho-slugs_ft3"]
        rps = JM.div(self.rpm, 60.0)
        vtip = rps * self.diameter * math.pi
        self.tip_mach = torch.sqrt(vtip * vtip + vel * vel) / P["atmosphere/a-fps"]
        spin = rps > 0.01
        if probe.ON:
            probe.hit("prop.rps_low", ~spin)
        self.J = torch.where(spin, vel / (self.diameter * torch.where(spin, rps, torch.ones_like(rps))),
                             JM.div(vel, self.diameter))
        power_avail = power - self.power_required(P, dt)
        ct = self.c_thrust.get(self.J) if self.fixed else self.c_thrust.get(self.J, self.pitch)
        ct = ct * self.ct_factor
        if self.ct_mach is not None:
            ct = ct * self.ct_mach.get(self.tip_mach)
        self.ct = ct
        thrust = ct * rps * rps * self.d4 * rho
        vel2sum = vel * torch.abs(vel) + (2.0 * thrust) / (rho * self.area)
        pos = vel2sum > 0.0
        if probe.ON:
            probe.hit("prop.vel2sum_positive", pos)
        one = torch.ones_like(vel2sum)
        self.vinduced = torch.where(pos, 0.5 * (-vel + torch.sqrt(torch.where(pos, vel2sum, one))),
                                    0.5 * (-vel - torch.sqrt(torch.where(pos, one, -vel2sum))))
        if self.p_factor > 0.0001:
            tv = torch.sqrt(lv[1] * lv[1] + lv[2] * lv[2])
            move = tv > 0.0001
            if probe.ON:
                probe.hit("prop.pfactor_shift", move)
            angle = torch.atan2(tv, vel + self.vinduced)
            factor = (self.sense * self.p_factor * angle) / torch.where(move, tv, one)
            self.act_y = torch.where(move, self.loc[1] + factor * lv[2], self.act_y)
            self.act_z = torch.where(move, self.loc[2] + factor * lv[1], self.act_z)
        omega = rps * 2.0 * math.pi
        self.thrust = thrust
        self.tq = (-self.sense * power) / torch.where(omega > 0.01, omega, 0.01)     # std::max(0.01, omega): NaN -> 0.01
        vh = [self.ixx * omega * self.sense * self.sense_multiplier, torch.zeros_like(like), torch.zeros_like(like)]
        spinning = omega > 0.01
        if probe.ON:
            probe.hit("prop.omega_low", ~spinning)
        excess = torch.where(spinning, power_avail / torch.where(spinning, omega, one), power_avail)
        rpm = (rps + JM.div(JM.div(excess, self.ixx), 2.0 * math.pi) * dt) * 60.0
        if probe.ON:
            probe.hit("prop.rpm_negative", rpm < 0.0)
        self.rpm = torch.where(rpm < 0.0, 0.0, rpm)
        pqri = [P["velocities/pi-rad_sec"], P["velocities/qi-rad_sec"], P["velocities/ri-rad_sec"]]
        z = torch.zeros_like(like)
        a = JM.cross(pqri, JM.mv(self.mT, vh))
        b = JM.mv(self.mT, [self.tq, z, z])
        self.mn0, self.mn1, self.mn2 = a[0] + b[0], a[1] + b[1], a[2] + b[2]
        return thrust

    # -------------------------------------------------------------- FGForce::GetBodyForces
    def forces(self, P, thrust=None):
        z = torch.zeros_like(self.thrust)
        fb = JM.mv(self.mT, [self.thrust, z, z])
        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        d = [IN2FT * (cg[0] - self.loc[0]), IN2FT * (self.act_y - cg[1]), IN2FT * (cg[2] - self.act_z)]
        mom = JM.cross(d, fb)
        return fb, [self.mn0 + mom[0], self.mn1 + mom[1], self.mn2 + mom[2]]

    def write(self, P):
        p = self.p
        P[p["x-position"]] = torch.full_like(self.rpm, self.loc[0])
        P[p["y-position"]], P[p["z-position"]] = self.act_y, self.act_z
        P[p["engine-rpm"]] = self.engine_rpm()
        P[p["propeller-rpm"]] = self.rpm
        P[p["advance-ratio"]] = self.J
        P[p["blade-angle"]] = self.pitch
        P[p["thrust-coefficient"]] = self.ct
        P[p["helical-tip-Mach"]] = self.tip_mach
        P[p["constant-speed-mode"]] = self.const_speed.to(torch.float64)
        P[p["prop-induced-velocity_fps"]] = self.vinduced
        P[p["propeller-power-ftlbps"]] = self.power_req
        P[p["propeller-torque-ftlb"]] = self.tq
        P[p["propeller-sense"]] = torch.full_like(self.rpm, self.sense)
        P[p["thrust-lbs"]] = self.thrust


class TurbineProp(Propeller):
    """A propeller driven by a <turbine_engine>: FGTurbine::Calculate hands its thrust in lbs to Thruster->Calculate(),
    which FGPropeller reads as the engine power (hp-units of ft*lbs/s, as FGPropeller::Calculate uses it). FGTurbine
    never sets the propeller's advance or feather input: they stay at the constructor's 0 / false; no reverse."""

    def __init__(self, thruster_el, doc, i, eng, device=None):
        super().__init__(thruster_el, doc, i, device)
        self.eng = eng

    def reset_to_ic(self, like):
        super().reset_to_ic(like)
        self.advance = torch.zeros_like(like)
        self.feather = torch.zeros_like(like, dtype=torch.bool)

    def calculate(self, P, thrust):
        t = super().calculate(P, self.eng.dt, thrust)
        self.write(P)                    # the tied properties are the live state: sync() reads them back next Calculate
        return t


# -------------------------------------------------------------------------------------------------------------- piston
class Piston:
    STATE = ("running", "starter", "starved", "magnetos", "boost_speed", "tmap", "map", "map_inhg", "hp", "ff_rate",
             "fuel_used", "thrust", "v_dot_air", "m_dot_air", "m_dot_fuel", "boost_loss_hp", "ce", "egt", "cht", "oil",
             "oil_p")
    owns_thruster = True

    def __init__(self, e, i, th, device=None):
        self.i = i
        self.th = th
        self.device = device
        # ---- FGPiston constructor: defaults (a Lycoming O-360, more or less), then the engine file
        self.cycles, self.idle_rpm, self.max_rpm, self.displacement = 4.0, 600.0, 2800.0, 360.0
        self.spark_fail_drop, self.max_hp = 1.0, 200.0
        min_mp, max_mp = 6.5, 28.5
        self.man_lag = 1.0
        isfc = -1.0
        self.ve0 = 0.85
        self.stroke, self.cylinders, self.head_mass, self.cr = 4.375, 4.0, 2.0, 8.5
        z_airbox = -999.0
        self.ram0, self.peak_mps = 1.0, 100.0
        self.fmep_dyn, self.fmep_static = 18400.0, 46500.0
        self.cooling0, self.friction0 = 0.5144444, 1.5
        self.starter_gain0, starter_torque, starter_rpm = 1.0, -1.0, -1.0
        n_boost, boost_override, boost_manual = 0, 0, 0
        takeoff_boost, self.boost_loss0 = 0.0, 0.0
        rated_boost = [0.0] * MAX_BOOST_SPEEDS
        rated_power = [0.0] * MAX_BOOST_SPEEDS
        rated_alt = [0.0] * MAX_BOOST_SPEEDS
        rated_rpm = [2500.0] * MAX_BOOST_SPEEDS
        has = lambda t: e.find(t) is not None
        if has("minmp"):
            min_mp = _num(e, "minmp", None, "INHG")
        if has("maxmp"):
            max_mp = _num(e, "maxmp", None, "INHG")
        if has("man-press-lag"):
            self.man_lag = _num(e, "man-press-lag", None)
        if has("displacement"):
            self.displacement = _num(e, "displacement", None, "IN3")
        if has("maxhp"):
            self.max_hp = _num(e, "maxhp", None, "HP")
        if has("static-friction"):
            self.friction0 = _num(e, "static-friction", None, "HP")
        if has("sparkfaildrop"):
            v = 1 - _num(e, "sparkfaildrop", None)
            self.spark_fail_drop = 0 if v < 0 else (1 if v > 1 else v)
        if has("cycles"):
            self.cycles = _num(e, "cycles", None)
        if has("idlerpm"):
            self.idle_rpm = _num(e, "idlerpm", None)
        if has("maxrpm"):
            self.max_rpm = _num(e, "maxrpm", None)
        if has("bsfc"):
            isfc = _num(e, "bsfc", None, "LBS/HP*HR")
        if has("volumetric-efficiency"):
            self.ve0 = _num(e, "volumetric-efficiency", None)
        if has("compression-ratio"):
            self.cr = _num(e, "compression-ratio", None)
        if has("stroke"):
            self.stroke = _num(e, "stroke", None, "IN")
        if has("cylinders"):
            self.cylinders = _num(e, "cylinders", None)
        if has("cylinder-head-mass"):
            self.head_mass = _num(e, "cylinder-head-mass", None, "KG")
        if has("air-intake-impedance-factor"):
            z_airbox = _num(e, "air-intake-impedance-factor", None)
        if has("ram-air-factor"):
            self.ram0 = _num(e, "ram-air-factor", None)
        if has("cooling-factor"):
            self.cooling0 = _num(e, "cooling-factor", None)
        if has("starter-rpm"):
            starter_rpm = _num(e, "starter-rpm", None)
        if has("starter-torque"):
            starter_torque = _num(e, "starter-torque", None)
        if has("dynamic-fmep"):
            self.fmep_dyn = _num(e, "dynamic-fmep", None, "PA")
        if has("static-fmep"):
            self.fmep_static = _num(e, "static-fmep", None, "PA")
        if has("peak-piston-speed"):
            self.peak_mps = _num(e, "peak-piston-speed", None)
        if has("numboostspeeds"):
            n_boost = int(_num(e, "numboostspeeds", None))
            if has("boostoverride"):
                boost_override = int(_num(e, "boostoverride", None))
            if has("boostmanual"):
                boost_manual = int(_num(e, "boostmanual", None))
            if has("takeoffboost"):
                takeoff_boost = _num(e, "takeoffboost", None, "PSI")
            if has("boost-loss-factor"):
                self.boost_loss0 = _num(e, "boost-loss-factor", None)
            for k in range(MAX_BOOST_SPEEDS):
                if has(f"ratedboost{k + 1}"):
                    rated_boost[k] = _num(e, f"ratedboost{k + 1}", None, "PSI")
                if has(f"ratedpower{k + 1}"):
                    rated_power[k] = _num(e, f"ratedpower{k + 1}", None, "HP")
                if has(f"ratedrpm{k + 1}"):
                    rated_rpm[k] = _num(e, f"ratedrpm{k + 1}", None)
                if has(f"ratedaltitude{k + 1}"):
                    rated_alt[k] = _num(e, f"ratedaltitude{k + 1}", None, "FT")
        self.oil_relief = _num(e, "oil-pressure-relief-valve-psi", 60.0, "PSI")
        self.design_oil_temp = _num(e, "design-oil-temp-degK", 358.0, "DEGK") if has("design-oil-temp-degK") else 358.0
        self.oil_p_rpm_max = self.max_rpm * 0.75
        if has("oil-pressure-rpm-max"):
            self.oil_p_rpm_max = _num(e, "oil-pressure-rpm-max", None)
        self.oil_visc = _num(e, "oil-viscosity-index", 0.25)
        tabs = {t.get("name"): t for t in e.findall("table")}
        for name in tabs:
            assert name in ("COMBUSTION", "MIXTURE"), f"unknown piston table {name}"
        self.t_comb = InternalTable(tabs["COMBUSTION"], device) if "COMBUSTION" in tabs else \
            InternalTable(pairs=_COMBUSTION, device=device)
        self.t_mix = InternalTable(tabs["MIXTURE"], device) if "MIXTURE" in tabs else \
            InternalTable(pairs=_MIXTURE, device=device)
        if starter_rpm < 0.0:
            starter_rpm = 2 * self.idle_rpm
        if starter_torque < 0:
            starter_torque = self.max_hp * 0.4
        self.starter_rpm, self.starter_torque = starter_rpm, starter_torque
        self.disp_si = self.displacement * IN3TOM3
        rated_mps = (self.max_rpm * self.stroke) / 360
        if isfc < 0:
            pmep = 29.92 - max_mp
            pmep *= INHGTOPA * self.ve0
            fmep = (self.fmep_dyn * rated_mps * FTTOM + self.fmep_static)
            hp_loss = ((pmep + fmep) * self.disp_si * self.max_rpm) / (self.cycles * 22371)
            isfc = (1.1 * self.displacement * self.max_rpm * self.ve0 * (max_mp / 29.92)) / \
                (9411 * (self.max_hp + hp_loss - self.friction0))
        if max_mp > 29.9:
            max_mp = 29.9
        min_map = min_mp * INHGTOPA
        max_map = max_mp * INHGTOPA
        if z_airbox < 0.0:
            ze = self.peak_mps / rated_mps
            z_airbox = (STANDARD_PRESSURE * ze / max_map) - ze
        self.z_throttle = (self.peak_mps / ((self.idle_rpm * self.stroke) / 360)) * \
            (STANDARD_PRESSURE / min_map - 1) - z_airbox
        self.isfc0, self.z_airbox0 = isfc, z_airbox
        # ---- turbo / supercharger configuration (constructor, after the property ties)
        self.takeoff_boost_on = takeoff_boost > rated_boost[0]
        bm = [1.0] * MAX_BOOST_SPEEDS
        rated_map = [100000.0] * MAX_BOOST_SPEEDS
        takeoff_map = [100000.0] * MAX_BOOST_SPEEDS
        switch_p = [0.0] * (MAX_BOOST_SPEEDS - 1)
        switch_alt = [0.0] * (MAX_BOOST_SPEEDS - 1)
        self.switch_hyst = 0.0
        assert n_boost <= MAX_BOOST_SPEEDS
        for k in range(n_boost):
            bad = rated_boost[k] <= 0.0 or rated_power[k] <= 0.0 or rated_alt[k] < 0.0 \
                or (k > 0 and rated_alt[k] < rated_alt[k - 1])
            if bad:
                n_boost -= 1
                break
            if k < n_boost - 1:
                if switch_alt[k] < rated_alt[k]:
                    switch_alt[k] = rated_alt[k] + 1000
                switch_p[k] = std_pressure_100k(switch_alt[k]) * PSFTOPA
                self.switch_hyst = 1000
            rated_map[k] = STANDARD_PRESSURE + rated_boost[k] * 6895
            if takeoff_boost > rated_boost[0]:
                takeoff_map[k] = rated_map[k] + ((takeoff_boost - rated_boost[0]) * 6895)
                self.takeoff_boost_on = True
            else:
                takeoff_map[k] = rated_map[k]
                self.takeoff_boost_on = False
            bm[k] = rated_map[k] / (std_pressure_100k(rated_alt[k]) * PSFTOPA)
        self.n_boost = n_boost
        self.boosted = n_boost > 0
        self.boost_override = boost_override == 1
        self.boost_manual = boost_manual == 1
        dev = device
        mk = lambda v: torch.tensor(v, dtype=torch.float64, device=dev)
        self.boost_k = mk([(bm[k] - 1) / rated_rpm[k] for k in range(MAX_BOOST_SPEEDS)])
        self.rated_map, self.takeoff_map = mk(rated_map), mk(takeoff_map)
        self.switch_p = mk(switch_p + [0.0])
        # ---- properties / inputs
        self.thr_pos_name = indexed("fcs/throttle-pos-norm", i)
        self.thr_cmd = self.thr_pos_name
        self.mix_name = indexed("fcs/mixture-pos-norm", i)
        self.adv_name = indexed("fcs/advance-pos-norm", i)
        self.fth_name = indexed("fcs/feather-pos-norm", i)
        self.p = {k: eng_prop(i, k) for k in ("power-hp", "friction-hp", "bsfc-lbs_hphr", "starter-norm",
                                              "volumetric-efficiency", "map-pa", "map-inhg",
                                              "air-intake-impedance-factor", "ram-air-factor", "cooling-factor",
                                              "boost-speed", "cht-degF", "oil-temperature-degF", "oil-pressure-psi",
                                              "egt-degF", "boostloss-factor", "boostloss-hp", "AFR", "set-running",
                                              "fuel-flow-rate-pps", "fuel-flow-rate-gph", "fuel-used-lbs")}
        # engine functions (FGModelFunctions::Load): every <function>, pre unless type="post"
        self.pre, self.post = [], []
        for f in e.findall("function"):
            ftype = f.get("type")
            fobj = Function(f, device, prefix=i)
            if ftype in (None, "", "pre"):
                self.pre.append(fobj)
            elif ftype == "post":
                self.post.append(fobj)
            else:
                raise NotImplementedError(f"engine function type {ftype}")
        self.fuel_density = 6.02
        self.idle08 = self.idle_rpm * 0.8
        self.mix_override = None

    # -------------------------------------------------------------- state
    def state_refs(self):
        return [(self, a) for a in Piston.STATE]

    def steady_done(self):
        self.mix_override = None          # GetSteadyState is over: the next frame loads the FCS values again

    def reset_to_ic(self, like):
        """FGEngine::ResetToIC; the members FGPiston::ResetToIC takes from the inputs are set in after_reset. A freshly
        loaded engine: magnetos off, boost speed 0, every derived quantity 0."""
        z = torch.zeros_like(like)
        f = torch.zeros_like(like, dtype=torch.bool)
        self.running, self.starter, self.starved = f.clone(), f.clone(), f.clone()
        self.magnetos = _long(0, like)
        self.boost_speed = _long(0, like)
        self.hp, self.ff_rate, self.fuel_used, self.thrust = z.clone(), z.clone(), z.clone(), z.clone()
        self.v_dot_air, self.m_dot_air, self.m_dot_fuel = z.clone(), z.clone(), z.clone()
        self.boost_loss_hp, self.ce, self.oil_p = z.clone(), z.clone(), z.clone()
        self.mix_override = None

    def after_reset(self, P):
        """FGPiston::ResetToIC: manifold pressure from the load-time pressure, oil / head / exhaust temperature =
        the load-time air temperature."""
        like = P["aero/qbar-psf"]
        self.map = P["atmosphere/P-psf"] * PSFTOPA
        self.tmap = self.map.clone()
        self.map_inhg = P["atmosphere/P-psf"] * 0.014138
        t = JM.div(P["atmosphere/T-R"], 1.8)
        self.egt, self.cht, self.oil = t.clone(), t.clone(), t.clone()
        self.th.set_rpm(0.0, like)

    def _par(self, P, key, const):
        name = self.p[key]
        return P[name] if name in P else const

    def run_functions(self, P, fns):
        for f in fns:
            if f.name:
                P[f.name] = _t(f(lambda n: P[n]), P["aero/qbar-psf"])

    def set_prop(self, P, name, v, rows):
        p = self.p
        if name == p["set-running"]:
            self.running = torch.where(rows, v != 0.0, self.running)
        elif name == p["boost-speed"]:
            self.boost_speed = torch.where(rows, torch.trunc(v).to(torch.long), self.boost_speed)
        elif name == p["power-hp"]:
            self.hp = torch.where(rows, v, self.hp)
        elif name == p["map-pa"]:
            self.map = torch.where(rows, v, self.map)
        elif name == p["map-inhg"]:
            self.map_inhg = torch.where(rows, v, self.map_inhg)
        else:
            return self.th.set_prop(P, name, v, rows)
        return True

    # -------------------------------------------------------------- InitRunning
    def init_running(self, P, dt_last, th):
        """FGPiston::InitRunning: magnetos both, the propulsion copy of the mixture = pressure ratio · 1.3 (until the
        next frame loads the FCS value), propeller at twice idle RPM, running. GetSteadyState does the rest."""
        like = P["aero/qbar-psf"]
        self.magnetos = _long(3, like)
        self.mix_override = P["atmosphere/delta"] * 1.3
        th.set_rpm(2.0 * self.idle_rpm / th.gear_ratio, like)
        self.running = torch.ones_like(self.running)

    def calc_fuel_need(self, dt):
        """FGPiston::CalcFuelNeed (ConsumeFuel calls it when not starved): the flow was set in Calculate."""
        self.ff_rate_new = self.ff_rate
        return self.ff_rate * dt

    # -------------------------------------------------------------- FGPiston::Calculate
    def calculate(self, P, dt, thr_override=None):
        th = self.th
        like = P["aero/qbar-psf"]
        one = torch.ones_like(like)
        p_amb = P["atmosphere/P-psf"] * PSFTOPA
        p_tot = P["propulsion/pt-lbs_sqft"] * PSFTOPA
        p_ram = (p_tot - p_amb) * self._par(P, "ram-air-factor", self.ram0) + p_amb
        t_amb = JM.div(P["atmosphere/T-R"], 1.8)
        name = self.p["set-running"]                      # tied settable members, possibly written by an FCS channel
        if name in P:
            self.running = P[name] != 0.0
        name = self.p["boost-speed"]
        if name in P:
            self.boost_speed = torch.trunc(P[name]).to(torch.long)
        self.run_functions(P, self.pre)

        rpm = th.engine_rpm()
        mps = JM.div(rpm * self.stroke, 360.0)
        ias = P["velocities/vc-kts"]
        thr = P[self.thr_cmd] if thr_override is None else _t(thr_override, like)
        mix = P[self.mix_name] if self.mix_override is None else self.mix_override

        # ---- doEngineStartup
        spark = self.magnetos != 0
        fuel = self.ff_rate > 0.0
        cranking = self.starter
        can = spark & fuel
        low = rpm < self.idle08
        if probe.ON:
            probe.hit("piston.running_stop", self.running & ~(can & ~low))
            probe.hit("piston.running_stop_rpm", self.running & can & low)
            probe.hit("piston.start_windmill", ~self.running & can & (rpm > self.idle08))
        running = torch.where(self.running, can & ~low, can & (rpm > self.idle08))

        # ---- doBoostControl
        bs = self.boost_speed
        if self.boosted:
            if self.boost_manual:
                bs = torch.clamp(bs, 0, self.n_boost - 1)
            else:
                hyst = self.switch_hyst
                up = (bs < self.n_boost - 1) & (p_amb < self.switch_p[bs.clamp(max=MAX_BOOST_SPEEDS - 1)] - hyst)
                if probe.ON:
                    probe.hit("piston.boost_up", up)
                bs = torch.where(up, bs + 1, bs)
                down = (bs > 0) & (p_amb > self.switch_p[(bs - 1).clamp(min=0)] + hyst)
                if probe.ON:
                    probe.hit("piston.boost_down", down)
                bs = torch.where(down, bs - 1, bs)
        self.boost_speed = bs

        # ---- doMAP
        zt = (1 - thr) * (1 - thr) * self.z_throttle
        moving = mps > 0
        ze = torch.where(moving, JM.rdiv(self.peak_mps, torch.where(moving, mps, one)), 999999.0)
        z_air = self._par(P, "air-intake-impedance-factor", self.z_airbox0)
        coef = ze / ((ze + z_air) + zt)
        dmap = self.tmap - p_ram * coef
        if self.man_lag > dt:
            dmap = dmap * (dt / self.man_lag)
        tmap = self.tmap - dmap
        ve = self._par(P, "volumetric-efficiency", self.ve0)
        pmep = (tmap - p_amb) * ve
        if self.boosted:
            top = (thr > 0.98) if self.takeoff_boost_on else torch.zeros_like(thr, dtype=torch.bool)
            bf = self.boost_k[bs] * rpm + 1
            map_pa = tmap * bf
            if not self.boost_override:
                cap = torch.where(top, self.takeoff_map[bs], self.rated_map[bs])
                if probe.ON:
                    probe.hit("piston.boost_clip", map_pa > cap)
                map_pa = torch.where(map_pa > cap, cap, map_pa)
        else:
            map_pa = tmap
        blf_name = self.p["boostloss-factor"]
        if self.boost_loss0 > 0.0:
            blf = P[blf_name] if blf_name in P else torch.full_like(like, self.boost_loss0)
            gamma, nstage = 1.414, 1
            ratio = map_pa / tmap
            loss = JM.div(nstage * tmap * self.v_dot_air * gamma, gamma - 1) * \
                (torch.pow(ratio, (gamma - 1) / (nstage * gamma)) - 1) * blf / 745.7
            boost_loss = torch.where(blf > 0.0, loss, torch.zeros_like(like))
        else:
            boost_loss = torch.zeros_like(like)
        map_inhg = JM.div(map_pa, INHGTOPA)

        # ---- doAirFlow
        gamma = 1.3
        small = map_pa < 1.0
        if probe.ON:
            probe.hit("piston.map_below_1pa", small)
        mratio = torch.where(small, self.cr, p_amb / torch.where(small, one, map_pa))
        if probe.ON:
            probe.hit("piston.mratio_clipped", mratio > self.cr)
        mratio = torch.where(mratio > self.cr, self.cr, mratio)
        vex = ((gamma - 1) / gamma) + JM.div(self.cr - mratio, gamma * (self.cr - 1))
        rho_air = p_amb / (R_AIR * t_amb)
        swept = JM.div(self.disp_si * JM.div(rpm, 60.0), 2.0)
        v_dot_air = swept * (ve * vex)
        m_dot_air = v_dot_air * (map_pa / (R_AIR * t_amb))

        # ---- doFuelFlow
        eq = (1.3 * mix) * 101325.0 / p_amb
        m_dot_fuel = JM.div(m_dot_air * eq, 14.7)
        ff = m_dot_fuel * 2.2046
        if probe.ON:
            probe.hit("piston.starved", self.starved)
        z = torch.zeros_like(like)
        eq = torch.where(self.starved, z, eq)
        ff = torch.where(self.starved, z, ff)
        m_dot_fuel = torch.where(self.starved, z, m_dot_fuel)
        pph = ff * 3600

        # ---- doEnginePower
        sfhp = self._par(P, "friction-hp", self.friction0)
        isfc = self._par(P, "bsfc-lbs_hphr", self.isfc0)
        me = self.t_mix.get(m_dot_fuel / m_dot_air)
        fmep_run = (-self.fmep_dyn * mps * FTTOM) - self.fmep_static
        if probe.ON:
            probe.hit("piston.spark_fail", running & (self.magnetos != 3))
        power = torch.where(self.magnetos != 3, torch.full_like(like, self.spark_fail_drop), one)
        ihp_run = (pph / isfc) * me * power - sfhp
        rpm1 = torch.where(rpm < 1.0, 1.0, rpm)
        k_torque = torch.where(rpm < self.starter_rpm, 1.0 - JM.div(rpm, self.starter_rpm), 0.0)
        torque = self.starter_torque * k_torque * self._par(P, "starter-norm", self.starter_gain0)
        ihp_crank = JM.div(torque * rpm1, 5252.0)
        if probe.ON:
            probe.hit("piston.cranking", ~running & cranking)
            probe.hit("piston.not_running_idle", ~running & ~cranking)
        ihp = torch.where(running, ihp_run, torch.where(cranking, ihp_crank, -sfhp))
        fmep = torch.where(running, fmep_run, z)
        pumping = JM.div((pmep + fmep) * self.disp_si * rpm, self.cycles * 22371)
        hp = (ihp + pumping) - boost_loss
        if probe.ON:
            probe.hit("piston.ihp_below_threshold", running & (ihp < 0.1250))
        running = running & ~(ihp < 0.1250)

        # ---- doEGT
        burning = running & (m_dot_air > 0.0)
        if probe.ON:
            probe.hit("piston.egt_burning", burning)
            probe.hit("piston.egt_cooling", ~burning)
        ce = self.t_comb.get(eq)
        enthalpy = m_dot_fuel * CALORIFIC_VALUE_FUEL * ce * 0.30
        heat_cap = (CP_AIR * m_dot_air) + (CP_FUEL * m_dot_fuel)
        egt_burn = t_amb + enthalpy / heat_cap
        egt_cool = self.egt + JM.div(t_amb - self.egt, 100.0) * dt
        egt = torch.where(burning, egt_burn, egt_cool)
        ce = torch.where(burning, ce, z)

        # ---- doCHT
        h1, h2, h3 = -95.0, -3.95, -140.0
        area = self.displacement / 360.0
        mass = self.head_mass * self.cylinders
        tdiff = self.cht - t_amb
        v_app = ias * self._par(P, "cooling-factor", self.cooling0)
        m_cool = (area * v_app) * rho_air
        dq_comb = m_dot_fuel * CALORIFIC_VALUE_FUEL * ce * 0.33
        dq_forced = (h2 * m_cool * tdiff) + JM.div(h3 * rpm * tdiff, self.max_rpm)
        dq_free = h1 * tdiff * area
        dq = dq_comb + dq_forced + dq_free
        cht = self.cht + JM.div(dq, 800.0 * mass) * dt

        # ---- doOilTemperature
        target = cht + 0.667 * (t_amb - cht)
        circ = self.oil_p > 5.0
        tc = torch.where(circ, JM.rdiv(5000.0, torch.where(circ, self.oil_p, one)), 1000.0)
        oil = self.oil + ((target - self.oil) / tc) * dt

        # ---- doOilPressure
        op = (self.oil_relief / self.oil_p_rpm_max) * rpm
        op = torch.where(op >= self.oil_relief, self.oil_relief, op)
        op = op + JM.div((self.design_oil_temp - oil) * self.oil_visc * op, self.oil_relief)

        # ---- the propeller
        th.advance = P[self.adv_name]
        th.feather = P[self.fth_name] != 0.0
        p_ftlb = hp * HPTOFTLBSSEC
        p_ftlb = torch.where(rpm <= 0.1, torch.where(p_ftlb < 0.0, 0.0, p_ftlb), p_ftlb)
        thrust = th.calculate(P, dt, p_ftlb)

        self.running, self.tmap, self.map, self.map_inhg = running, tmap, map_pa, map_inhg
        self.hp, self.ff_rate, self.v_dot_air, self.m_dot_air, self.m_dot_fuel = hp, ff, v_dot_air, m_dot_air, m_dot_fuel
        self.boost_loss_hp, self.ce, self.egt, self.cht, self.oil, self.oil_p = boost_loss, ce, egt, cht, oil, op
        self.write(P, None)               # the tied properties are live in JSBSim: functions and channels read the current ones
        self.run_functions(P, self.post)
        return thrust

    def write(self, P, thrust):
        p = self.p
        P[p["power-hp"]] = self.hp
        P[p["map-pa"]] = self.map
        P[p["map-inhg"]] = self.map_inhg
        P[p["boost-speed"]] = self.boost_speed.to(torch.float64)
        P[p["cht-degF"]] = 1.8 * self.cht - 459.4
        P[p["oil-temperature-degF"]] = 1.8 * self.oil - 459.4
        P[p["oil-pressure-psi"]] = self.oil_p
        P[p["egt-degF"]] = 1.8 * self.egt - 459.4
        has_fuel = self.m_dot_fuel > 0.0
        P[p["AFR"]] = torch.where(has_fuel, self.m_dot_air / torch.where(has_fuel, self.m_dot_fuel,
                                                                           torch.ones_like(self.hp)),
                                  torch.full_like(self.hp, math.inf))
        if self.boost_loss0 > 0.0:
            P[p["boostloss-hp"]] = self.boost_loss_hp
        P[p["set-running"]] = self.running.to(torch.float64)
        P[p["fuel-flow-rate-pps"]] = self.ff_rate
        P[p["fuel-flow-rate-gph"]] = JM.div(self.ff_rate * 3600, self.fuel_density)
        P[p["fuel-used-lbs"]] = self.fuel_used
        self.th.write(P)
