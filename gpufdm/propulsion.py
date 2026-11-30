"""FGPropulsion + FGTank + FGTurbine + FGThruster (direct), batched (JSBSim 1.3.1).

    prop = Propulsion(aircraft, device)      # gpufdm.model.Aircraft: every <tank>, every <engine> with its thruster
    prop.reset_to_ic(P)                      # FGEngine/FGTurbine::ResetToIC, tank contents from P (the loaded values)
    prop.step(P, dt)                         # FGPropulsion::Run (dt = 0 inside RunIC: the turbines go to tpTrim)
    prop.set_starter(True)                   # propulsion/starter_cmd = 1 (all engines: active_engine is -1)
    prop.init_running(P, dt_last)            # propulsion/set-running = -1: SetEngineRunning + InitRunning + GetSteadyState

FGPropulsion::Run, per engine in order: Calculate (uses the Starved flag ConsumeFuel set in the previous frame),
ConsumeFuel (fuel drawn equally from the fed tanks of the lowest priority level that still has fuel; then Starved),
the thruster's body force and moment about the CG added to the totals; then every tank's Calculate (external flow),
the total fuel (before DoRefuel), DoRefuel. ConsumeFuel is skipped while JSBSim's trim flag is set
(GetSteadyState).

FGTurbine: every phase of Calculate (tpOff with windmilling, tpRun, tpSpinUp, tpStart, tpStall, tpSeize, tpTrim),
augmentation methods 0, 1 and 2, water injection, the default FGSpoolUp / FGSimplifiedTSFC or the engine's own
N1SpoolUp … / tsfc / atsfc functions. The phase lives per batch row. Not ported (no property, no effect on the
flight): EGT, oil temperature and pressure, nozzle position, EPR.

Other engines: piston.py (FGPiston + FGPropeller), turboprop.py (FGTurboProp), rocket.py (FGRocket + FGNozzle, liquid and
solid; oxidizer tanks and solid grains live here), electric.py (FGElectric). A thruster with <orient> follows the
pitch-angle-rad / yaw-angle-rad properties (thrust vectoring); a propeller's transform is fixed.

Engine properties (engine 0 without [0]): propulsion/engine[i]/{n1, n2, thrust-lbs, fuel-flow-rate-pps,
fuel-flow-rate-gph, fuel-used-lbs, set-running, stalled, seized, tsfc, atsfc, injection_cmd, InjectionTimer,
InjWaterNorm} and the engine functions (propulsion/engine[i]/IdleThrust ...). Tanks: propulsion/tank[i]/{contents-lbs,
pct-full}. Totals: propulsion/total-fuel-lbs, propulsion/total-oxidizer-lbs, forces/fb{x,y,z}-prop-lbs, moments/{l,m,n}-prop-lbsft.
"""
import math

import torch

from gpufdm import jsbmath as JM
from gpufdm import probe
from gpufdm import units as U
from gpufdm.props import canon, indexed
from gpufdm.xmlfn import Function

IN2FT = 1.0 / 12.0
LBTOSLUG = 1.0 / 32.174049
ENGINES = {"turbine_engine", "piston_engine", "turboprop_engine", "rocket_engine", "electric_engine"}
THRUSTERS = {"direct", "propeller", "nozzle"}

OFF, RUN, SPINUP, START, STALL, SEIZE, TRIM = range(7)


def tank_prop(i, leaf):
    """JSBSim names the first of an indexed property without [0]: propulsion/tank/..., propulsion/tank[1]/..."""
    return f"{indexed('propulsion/tank', i)}/{leaf}"


def eng_prop(i, leaf):
    return f"{indexed('propulsion/engine', i)}/{leaf}"


def _num(el, tag, default, unit=None):
    """FindElementValueAsNumber[ConvertTo] (default when missing)."""
    e = el.find(tag) if el is not None else None
    if e is None:
        return default
    return U.convert(float(e.text), e.get("unit"), unit) if unit else float(e.text)


def _triplet(el, unit="IN"):
    return U.triplet(el, unit)


def _seek(v, target, accel, decel, dt):
    """FGTurbine::Seek: move toward target at accel (up) / decel (down) per second, no overshoot."""
    down = torch.maximum(v - dt * decel, target)
    up = torch.minimum(v + dt * accel, target)
    return torch.where(v > target, down, torch.where(v < target, up, v))


def _t(x, like):
    return x.to(torch.float64).expand_as(like) if torch.is_tensor(x) else torch.full_like(like, float(x))


# ------------------------------------------------------------------------------------------------------------ tanks
class Tank:
    def __init__(self, el, i):
        self.i = i
        self.type = el.get("type")
        assert self.type in ("FUEL", "OXIDIZER"), f"tank type {self.type} not ported"
        self.loc = _triplet(el.find("location"))
        de = el.find("drain_location")
        self.drain = _triplet(de) if de is not None else list(self.loc)
        self.radius = _num(el, "radius", 0.0, "IN")
        self.inertia_factor = _num(el, "inertia_factor", 1.0)
        self.capacity = _num(el, "capacity", 0.00001, "LBS")
        if self.capacity == 0:
            self.capacity = 0.00001
        unusable_vol = _num(el, "unusable-volume", 0.0, "GAL")
        density = _num(el, "density", 6.6, "LBS/GAL")
        ft = el.find("type")
        if ft is not None:
            density = _FUEL_DENSITY.get(ft.text.strip(), 6.6)
        # GetUnusable() = UnusableVol * Density with the Density current when it is asked (after ProcessFuelName)
        # solid propellant grain (FGTank constructor): the density is the grain's (slugs/in^3), from its geometry
        self.grain = None
        g = el.find("grain_config")
        if g is not None:
            self.grain = g.get("type")
            assert self.grain in ("CYLINDRICAL", "ENDBURNING"), f"grain type {self.grain} not ported"
            self.length = _num(g, "length", 0.0, "IN")
            self.inner_radius = _num(g, "bore_diameter", 0.0, "IN") / 2.0
            if self.grain == "CYLINDRICAL":
                assert self.radius > self.inner_radius, "The bore diameter should be smaller than the total grain diameter!"
                vol = math.pi * self.length * (self.radius * self.radius - self.inner_radius * self.inner_radius)
            else:
                vol = math.pi * self.length * self.radius * self.radius
            density = (self.capacity * LBTOSLUG) / vol
            if ft is not None:
                density = _FUEL_DENSITY.get(ft.text.strip(), 6.6)
        self.density = density
        self.unusable = unusable_vol * density
        self.standpipe = _num(el, "standpipe", 0.0, "LBS")

    def xyz(self, contents):
        """GetXYZ: drain + (Contents/Capacity)·(location − drain), per axis."""
        f = contents / self.capacity
        return [self.drain[a] + f * (self.loc[a] - self.drain[a]) for a in range(3)]

    def inertia(self, contents):
        """CalculateInertias: a solid grain (cylindrical bore / end burning) from the volume left, else the liquid
        'shrinking snowball' (0 without a radius)."""
        if self.grain is not None:
            mass = contents * LBTOSLUG
            vol = JM.div(contents * LBTOSLUG, self.density)
            r2 = self.radius * self.radius
            if self.grain == "CYLINDRICAL":
                inner = torch.sqrt(r2 - JM.div(vol, math.pi * self.length))
                rad_sum = JM.div(r2 + inner * inner, 144.0)
                ixx = 0.5 * mass * rad_sum
                iyy = JM.div(mass * (3.0 * rad_sum + self.length * self.length / 144.0), 12.0)
            else:
                length = JM.div(vol, math.pi * r2)
                ixx = JM.div(0.5 * mass * r2, 144.0)
                iyy = JM.div(mass * (3.0 * r2 + length * length), 144.0 * 12.0)
            return ixx, iyy, iyy
        if self.radius > 0.0:
            mass = contents * LBTOSLUG
            v = mass * self.inertia_factor * 0.4 * self.radius * self.radius / 144.0
            return v, v, v
        return 0.0, 0.0, 0.0


_FUEL_DENSITY = {"AVGAS": 6.02, "JET-A": 6.74, "JET-A1": 6.74, "JET-B": 6.48, "JP-1": 6.76, "JP-2": 6.38, "JP-3": 6.34,
                 "JP-4": 6.48, "JP-5": 6.81, "JP-6": 6.55, "JP-7": 6.61, "JP-8": 6.66, "JP-8+100": 6.66, "RP-1": 6.73,
                 "T-1": 6.88, "ETHANOL": 6.58, "HYDRAZINE": 8.61, "F-34": 6.66, "F-35": 6.74, "F-40": 6.48,
                 "F-44": 6.81, "AVTAG": 6.48, "AVCAT": 6.81}


# --------------------------------------------------------------------------------------------------------- thruster
def thruster_matrix(thruster_el):
    """FGThruster constructor: the FGForce custom transform mT from <pointing> (a fixed nozzle: first column only,
    no gimbal and no reverser) or <orient> (FGForce::UpdateCustomTransformMatrix). Returns (mT, from_orient)."""
    pt = thruster_el.find("pointing")
    if pt is not None:
        p = _triplet(pt)
        return [[p[0], 0.0, 0.0], [p[1], 0.0, 0.0], [p[2], 0.0, 0.0]], False
    r, p, y = _triplet(thruster_el.find("orient"), "RAD")
    cp, sp, cr, sr, cy, sy = math.cos(p), math.sin(p), math.cos(r), math.sin(r), math.cos(y), math.sin(y)
    srsp, crcy, crsy = sr * sp, cr * cy, cr * sy
    return [[cp * cy, srsp * cy - crsy, crcy * sp + sr * sy],
            [cp * sy, srsp * sy + crcy, crsy * sp - sr * cy],
            [-sp, sr * cp, cr * cp]], True


class DirectThruster:
    """FGThruster (direct) + FGForce with the custom transform built from <orient> (or <pointing>)."""

    def __init__(self, thruster_el, doc, i):
        assert doc.tag == "direct", f"thruster <{doc.tag}> not ported"
        self.i = i
        self.loc = _triplet(thruster_el.find("location"))
        self.mT, self.has_reverser = thruster_matrix(thruster_el)
        self.reverser = eng_prop(i, "reverser-angle-rad")
        # a thruster with <orient> (not <pointing>) has the pitch-angle-rad / yaw-angle-rad properties: writing one
        # (thrust vectoring from a flight-control channel) rebuilds the custom transform (FGForce::SetPitch / SetYaw)
        self.rpy = _triplet(thruster_el.find("orient"), "RAD") if self.has_reverser else None
        self.pitch_name, self.yaw_name = eng_prop(i, "pitch-angle-rad"), eng_prop(i, "yaw-angle-rad")

    def matrix(self, P):
        """mT, rebuilt (FGForce::UpdateCustomTransformMatrix) when the pitch or yaw angle property was written."""
        if self.rpy is None or (self.pitch_name not in P and self.yaw_name not in P):
            return self.mT
        r, p, y = self.rpy
        p = P[self.pitch_name] if self.pitch_name in P else p
        y = P[self.yaw_name] if self.yaw_name in P else y
        cp, sp, cr, sr, cy, sy = torch.cos(p) if torch.is_tensor(p) else math.cos(p), \
            torch.sin(p) if torch.is_tensor(p) else math.sin(p), math.cos(r), math.sin(r), \
            torch.cos(y) if torch.is_tensor(y) else math.cos(y), torch.sin(y) if torch.is_tensor(y) else math.sin(y)
        srsp, crcy, crsy = sr * sp, cr * cy, cr * sy
        return [[cp * cy, srsp * cy - crsy, crcy * sp + sr * sy],
                [cp * sy, srsp * sy + crcy, crsy * sp - sr * cy],
                [-sp, sr * cp, cr * cp]]

    def state_refs(self):
        return []

    def calculate(self, P, tt):
        """FGThruster::Calculate: Thrust = cos(ReverserAngle)·tt."""
        rev = P[self.reverser] if (self.has_reverser and self.reverser in P) else torch.zeros_like(tt)
        return torch.cos(rev) * tt

    def forces(self, P, thrust):
        """FGForce::GetBodyForces with vFn = (Thrust, 0, 0), vMn = 0: (vFb, vM about the CG)."""
        z = torch.zeros_like(thrust)
        Fn = [thrust, z, z]
        M = self.matrix(P)
        # FGMatrix33 * FGColumnVector3: tmp_i = v1*M(i,1); += v2*M(i,2); += v3*M(i,3)
        Fb = [((Fn[0] * M[r][0]) + Fn[1] * M[r][1]) + Fn[2] * M[r][2] for r in range(3)]
        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        d = [IN2FT * (cg[0] - self.loc[0]), IN2FT * (self.loc[1] - cg[1]), IN2FT * (cg[2] - self.loc[2])]
        mom = [d[1] * Fb[2] - d[2] * Fb[1], d[2] * Fb[0] - d[0] * Fb[2], d[0] * Fb[1] - d[1] * Fb[0]]
        return Fb, [0.0 + m for m in mom]


# ---------------------------------------------------------------------------------------------------------- turbine
class Turbine:
    STATE = ("phase", "n1", "n2", "n2norm", "ff", "running", "starter", "cutoff", "starved", "stalled", "seized",
             "aug", "injection", "inj_timer", "inj_water", "ctsfc", "fuel_used", "ff_rate", "thr_pos", "thrust")

    def __init__(self, doc, i, device=None):
        e = doc
        self.i = i
        self.mil = _num(e, "milthrust", 10000.0, "LBS")
        self.max = _num(e, "maxthrust", 10000.0, "LBS")
        self.bpr = _num(e, "bypassratio", 0.0)
        self.bleed = _num(e, "bleed", 0.0)
        self.ign_n1, self.ign_n2 = _num(e, "ignitionn1", 5.21), _num(e, "ignitionn2", 25.18)
        self.idle_n1, self.idle_n2 = _num(e, "idlen1", 30.0), _num(e, "idlen2", 60.0)
        self.max_n1, self.max_n2 = _num(e, "maxn1", 100.0), _num(e, "maxn2", 100.0)
        self.n1_spinup, self.n2_spinup = _num(e, "n1spinup", 1.0), _num(e, "n2spinup", 3.0)
        self.n1_start, self.n2_start = _num(e, "n1startrate", 1.4), _num(e, "n2startrate", 2.0)
        self.n1_spindown, self.n2_spindown = _num(e, "n1spindown", 2.0), _num(e, "n2spindown", 2.0)
        self.augmented = int(_num(e, "augmented", 0))
        self.augmethod = int(_num(e, "augmethod", 0))
        self.injected = int(_num(e, "injected", 0))
        self.inj_time = _num(e, "injection-time", 30.0)
        self.inj_water0 = 1.0 if e.find("injection-time") is not None else 0.0
        self.inj_n1inc, self.inj_n2inc = _num(e, "injection-N1-inc", 0.0), _num(e, "injection-N2-inc", 0.0)
        dw = e.find("disable-windmill")
        self.disable_windmill = dw is not None and dw.text.strip() not in ("0", "false")
        # FGTurbine::Load renames these functions propulsion/engine[#]/<name>; all <function>s are pre-functions
        special = ("IdleThrust", "MilThrust", "AugThrust", "Injection", "N1SpoolUp", "N1SpoolDown", "N2SpoolUp",
                   "N2SpoolDown")
        self.pre, self.post, self.fn = [], [], {}
        for f in e.findall("function"):
            name = f.get("name")
            ftype = f.get("type")
            fobj = Function(f, device, prefix=i)
            if name in special:
                fobj.name = eng_prop(i, name)
                self.fn[name] = fobj
            if ftype in (None, "", "pre"):
                self.pre.append(fobj)
            elif ftype == "post":
                self.post.append(fobj)
            else:
                raise NotImplementedError(f"engine function type {ftype}")
        assert "IdleThrust" in self.fn and "MilThrust" in self.fn
        self.tsfc_fn = self.atsfc_fn = None
        self.tsfc, self.atsfc = 0.8, 1.7
        te = e.find("tsfc")
        if te is not None:
            try:
                self.tsfc = float(te.text)
            except (TypeError, ValueError):
                self.tsfc_fn = Function(te, device, prefix=i)
        ae = e.find("atsfc")
        if ae is not None:
            try:
                self.atsfc = float(ae.text)
            except (TypeError, ValueError):
                self.atsfc_fn = Function(ae, device, prefix=i)
        self.idle_ff = math.pow(self.mil, 0.2) * 107.0
        self.n1_f, self.n2_f = self.max_n1 - self.idle_n1, self.max_n2 - self.idle_n2
        self.d_up1, self.d_dn1 = 1.0 * 90.0 / (self.bpr + 3.0), 2.4 * 90.0 / (self.bpr + 3.0)
        self.d_up2, self.d_dn2 = 1.0 * 90.0 / (self.bpr + 3.0), 3.0 * 90.0 / (self.bpr + 3.0)
        self.thr_cmd = indexed("fcs/throttle-pos-norm", i)
        self.p = {k: eng_prop(i, k) for k in ("n1", "n2", "thrust-lbs", "fuel-flow-rate-pps", "fuel-flow-rate-gph",
                                                 "fuel-used-lbs", "set-running", "stalled", "seized", "tsfc",
                                                 "atsfc", "injection_cmd", "InjectionTimer", "InjWaterNorm")}
        self.fuel_density = 6.02

    owns_thruster = False                       # the manager runs the thruster after Calculate (Piston: inside it)
    th = None                                   # a <propeller> thruster (C130's t56: FGTurbine Thruster->Calculate(thrust))
    dt = 0.0

    def state_refs(self):
        return [(self, a) for a in Turbine.STATE]

    def steady_done(self):
        pass

    def after_reset(self, P):
        """ResetToIC: correctedTSFC = TSFC->GetValue() with the load-time inputs: the loaded property value."""
        like = P["aero/qbar-psf"]
        self.ctsfc = P[self.p["tsfc"]].clone() if self.p["tsfc"] in P else self._tsfc(P, torch.zeros_like(like))

    def set_prop(self, P, name, v, rows):
        """The side effects of writing one of this engine's tied properties; True when the name is its own."""
        on = v != 0.0
        p = self.p
        if name == p["stalled"]:
            self.stalled = torch.where(rows, on, self.stalled)
        elif name == p["seized"]:
            self.seized = torch.where(rows, on, self.seized)
        elif name == p["injection_cmd"]:
            self.injection = torch.where(rows, on, self.injection)
        elif name == p["n1"]:                                # tied to the member N1 / N2 itself
            self.n1 = torch.where(rows, v, self.n1)
        elif name == p["n2"]:
            self.n2 = torch.where(rows, v, self.n2)
        elif self.th is not None:
            return self.th.set_prop(P, name, v, rows)
        else:
            return False
        return True

    def init_running(self, P, dt_last, th):
        """FGTurbine::InitRunning (Cutoff off, Running on, N1/N2 from the member ThrottlePos, one Calculate with the
        propulsion input dt of the last frame: SuspendIntegration does not reach it)."""
        self.cutoff = torch.zeros_like(self.cutoff)
        self.running = torch.ones_like(self.running)
        self.n2 = self.idle_n2 + self.thr_pos * self.n2_f
        self.n1 = self.idle_n1 + self.thr_pos * self.n1_f
        self.thrust = th.calculate(P, self.calculate(P, dt_last, thr_override=1.0))
        self.phase = torch.full_like(self.phase, RUN)

    # -------------------------------------------------------------- state
    def reset_to_ic(self, like):
        """FGEngine::ResetToIC + FGTurbine::ResetToIC (correctedTSFC := TSFC->GetValue() with N2norm 0)."""
        z = torch.zeros_like(like)
        f = torch.zeros_like(like, dtype=torch.bool)
        self.phase = torch.full_like(like, OFF, dtype=torch.long)
        self.n1, self.n2, self.n2norm, self.ff = z.clone(), z.clone(), z.clone(), z.clone()
        self.running, self.starter, self.starved, self.stalled, self.seized = (f.clone() for _ in range(5))
        self.cutoff = torch.ones_like(f)
        self.aug, self.injection = f.clone(), f.clone()
        self.inj_timer = z.clone()
        self.inj_water = torch.full_like(like, self.inj_water0)
        self.ctsfc = None                       # set from the first TSFC evaluation (needs T): see reset()
        self.fuel_used, self.ff_rate, self.thr_pos, self.thrust = z.clone(), z.clone(), z.clone(), z.clone()

    def _get(self, P):
        return lambda n: P[n]

    def _tsfc(self, P, n2norm):
        if self.tsfc_fn is not None:
            return _t(self.tsfc_fn(self._get(P)), n2norm)
        return self.tsfc * torch.sqrt(JM.div(P["atmosphere/T-R"], 389.7)) * (0.84 + (1.0 - n2norm) * (1.0 - n2norm))

    def _atsfc(self, P, like):
        return _t(self.atsfc_fn(self._get(P)), like) if self.atsfc_fn is not None else self.atsfc

    def _spool(self, P, which):
        """N1SpoolUp, … : the engine's function, else FGSpoolUp (uses the member N2norm, previous frame)."""
        f = self.fn.get(which)
        if f is not None:
            return _t(f(self._get(P)), self.n2)
        delay = {"N1SpoolUp": self.d_up1, "N1SpoolDown": self.d_dn1, "N2SpoolUp": self.d_up2,
                 "N2SpoolDown": self.d_dn2}[which]
        n = torch.clamp(self.n2norm + 0.1, max=1.0)
        dens_ratio = P["atmosphere/rho-slugs_ft3"] / P["atmosphere/rho-sl-slugs_ft3"]
        return JM.rdiv(delay, 1.0 + 3.0 * (1.0 - n) * (1.0 - n) * (1.0 - n) + (1.0 - dens_ratio))

    def run_functions(self, P, fns):
        for f in fns:
            if f.name:
                P[f.name] = _t(f(self._get(P)), P["aero/qbar-psf"])

    # -------------------------------------------------------------- FGTurbine::Calculate
    def calculate(self, P, dt, thr_override=None):
        """One Calculate with in.TotalDeltaT = dt. Returns the engine thrust (before the thruster)."""
        self.dt = dt
        self.run_functions(P, self.pre)
        get = self._get(P)
        qbar = P["aero/qbar-psf"]
        thr_in = P[self.thr_cmd] if thr_override is None else _t(thr_override, qbar)
        aug_cmd = torch.where(thr_in > 1.0, thr_in - 1.0, torch.zeros_like(thr_in))
        thr = torch.where(thr_in > 1.0, thr_in - aug_cmd, thr_in)
        self.thr_pos = thr
        if self.injected:
            self.injection = P[self.p["injection_cmd"]] != 0.0 if self.p["injection_cmd"] in P else self.injection
        phase, n1, n2 = self.phase, self.n1, self.n2
        running, starter, cutoff = self.running, self.starter, self.cutoff
        if dt > 0:
            leave = phase == TRIM
            go = leave & running & ~self.starved
            n2 = torch.where(go, self.idle_n2 + thr * self.n2_f, n2)
            n1 = torch.where(go, self.idle_n1 + thr * self.n1_f, n1)
            cutoff = torch.where(go, torch.zeros_like(cutoff), torch.where(leave, torch.ones_like(cutoff), cutoff))
            phase = torch.where(go, RUN, torch.where(leave, OFF, phase))
            if probe.ON:
                probe.hit("turbine.trim_to_run", go)
                probe.hit("turbine.trim_to_off", leave & ~go)
        phase = torch.where(~running & cutoff & starter & (phase == OFF), SPINUP, phase)
        phase = torch.where((starter | (qbar > 30.0)) & ~running & ~cutoff & (n2 > 15.0), START, phase)
        phase = torch.where(cutoff & (phase != SPINUP), OFF, phase)
        if dt == 0:
            phase = torch.full_like(phase, TRIM)
        phase = torch.where(self.starved, OFF, phase)
        phase = torch.where(self.stalled, STALL, phase)
        phase = torch.where(self.seized, SEIZE, phase)
        if probe.ON:
            probe.hit("turbine.phase_off", phase == OFF)
            probe.hit("turbine.phase_run", phase == RUN)
            probe.hit("turbine.phase_spinup", phase == SPINUP)
            probe.hit("turbine.phase_start", phase == START)
            probe.hit("turbine.phase_stall", phase == STALL)
            probe.hit("turbine.phase_seize", phase == SEIZE)
            probe.hit("turbine.phase_trim", phase == TRIM)
            probe.hit("turbine.starved", self.starved)
        if self.disable_windmill:
            if probe.ON:
                probe.hit("turbine.cfg_disable_windmill")
        if self.tsfc_fn is not None:
            if probe.ON:
                probe.hit("turbine.cfg_tsfc_function")
        if any(k in self.fn for k in ("N1SpoolUp", "N1SpoolDown", "N2SpoolUp", "N2SpoolDown")):
            if probe.ON:
                probe.hit("turbine.cfg_spool_functions")

        z = torch.zeros_like(qbar)
        ff = self.ff
        idlethrust = self.mil * _t(self.fn["IdleThrust"](get), qbar)
        milthrust = (self.mil - idlethrust) * _t(self.fn["MilThrust"](get), qbar)
        aug_fn = self.fn.get("AugThrust")
        maxlook = _t(aug_fn(get), qbar) if aug_fn is not None else None
        inj_fn = self.fn.get("Injection")

        # ---- tpRun
        inj_on = (self.injected == 1) & self.injection & (self.inj_water > 0) if self.injected == 1 else None
        n1f = torch.full_like(qbar, self.n1_f)
        n2f = torch.full_like(qbar, self.n2_f)
        if inj_on is not None:
            n1f = torch.where(inj_on, n1f + self.inj_n1inc, n1f)
            n2f = torch.where(inj_on, n2f + self.inj_n2inc, n2f)
        r_n2 = _seek(n2, self.idle_n2 + thr * n2f, self._spool(P, "N2SpoolUp"), self._spool(P, "N2SpoolDown"), dt)
        r_n1 = _seek(n1, self.idle_n1 + thr * n1f, self._spool(P, "N1SpoolUp"), self._spool(P, "N1SpoolDown"), dt)
        r_n2norm = (r_n2 - self.idle_n2) / n2f
        r_thrust = idlethrust + milthrust * r_n2norm * r_n2norm
        dry = ~self.aug
        c_tsfc = self._tsfc(P, r_n2norm)
        r_ctsfc = torch.where(dry, c_tsfc, self.ctsfc)
        ff_seek = _seek(ff, r_thrust * c_tsfc, 1000.0, 10000.0, dt)
        ff_dry = torch.clamp(ff_seek, min=self.idle_ff)
        if probe.ON:
            probe.hit("turbine.run_dry", (phase == RUN) & dry)
            probe.hit("turbine.run_ff_idle_clamp", (phase == RUN) & dry & (ff_seek < self.idle_ff))
        r_ff = torch.where(dry, ff_dry, ff)
        r_thrust = torch.where(dry, r_thrust * (1.0 - self.bleed), r_thrust)
        r_aug = self.aug
        if self.augmethod == 1:
            r_aug = (thr > 0.99) & (r_n2 > 97.0)
            if probe.ON:
                probe.hit("turbine.augmethod1_on", (phase == RUN) & r_aug)
        if self.augmented == 1 and self.augmethod < 2:
            ab = r_aug
            if probe.ON:
                probe.hit("turbine.augmented_maxthrust", (phase == RUN) & ab)
            t_ab = maxlook * self.max
            r_thrust = torch.where(ab, t_ab, r_thrust)
            r_ff = torch.where(ab, _seek(r_ff, t_ab * self._atsfc(P, qbar), 5000.0, 10000.0, dt), r_ff)
        if self.augmethod == 2:
            on = aug_cmd > 0.0
            if probe.ON:
                probe.hit("turbine.augmethod2_on", (phase == RUN) & on)
            tdiff = (self.max * maxlook) - r_thrust
            t_ab = r_thrust + tdiff * torch.clamp(aug_cmd, max=1.0)
            r_ff = torch.where(on, _seek(r_ff, t_ab * self._atsfc(P, qbar), 5000.0, 10000.0, dt), r_ff)
            r_thrust = torch.where(on, t_ab, r_thrust)
            r_aug = on
        r_injection, r_timer, r_water = self.injection, self.inj_timer, self.inj_water
        if inj_on is not None:
            timer = self.inj_timer + dt
            within = timer < self.inj_time
            r_timer = torch.where(inj_on, timer, self.inj_timer)
            look = _t(inj_fn(get), qbar) if inj_fn is not None else torch.ones_like(qbar)
            r_thrust = torch.where(inj_on & within, r_thrust * look, r_thrust)
            r_water = torch.where(inj_on, torch.where(within, 1.0 - (timer / self.inj_time), z), self.inj_water)
            r_injection = torch.where(inj_on & ~within, torch.zeros_like(self.injection), self.injection)
            if probe.ON:
                probe.hit("turbine.injection_on", (phase == RUN) & inj_on)
                probe.hit("turbine.injection_expired", (phase == RUN) & inj_on & ~within)
        r_phase = torch.where(cutoff | self.starved, OFF, RUN)

        # ---- tpOff
        o_ff = _seek(ff, z, 1000.0, 10000.0, dt)
        if not self.disable_windmill:
            o_n1 = _seek(n1, JM.div(qbar, 10.0), n1 / 2.0 + 0.1, JM.div(n1, self.n1_spindown), dt)
            o_n2 = _seek(n2, JM.div(qbar, 15.0), n2 / 2.0 + 0.1, JM.div(n2, self.n2_spindown), dt)
        else:
            o_n1 = _seek(n1, z, n1 / 2.0, JM.div(n1, self.n1_spindown), dt)
            o_n2 = _seek(n2, z, n2 / 2.0, JM.div(n2, self.n2_spindown), dt)

        # ---- tpSpinUp
        s_n2 = _seek(n2, torch.full_like(n2, self.ign_n2), self.n2_spinup, n2 / 2.0, dt)
        s_n1 = _seek(n1, torch.full_like(n1, self.ign_n1), self.n1_spinup, n1 / 2.0, dt)
        s_phase = torch.where(~starter, OFF, SPINUP)

        # ---- tpStart
        can = (n2 > 15.0) & ~self.starved
        below = n2 < self.idle_n2
        st_n2 = torch.where(can & below, _seek(n2, torch.full_like(n2, self.idle_n2), self.n2_start, n2 / 2.0, dt), n2)
        st_n1 = torch.where(can & below, _seek(n1, torch.full_like(n1, self.idle_n1), self.n1_start, n1 / 2.0, dt), n1)
        st_ff = torch.where(can & below, self.idle_ff * st_n2 / self.idle_n2, ff)
        abort = can & below & ~starter & (qbar < 30.0)
        st_phase = torch.where(~can, OFF, torch.where(below, torch.where(abort, OFF, START), RUN))
        st_running = can & ~below
        st_starter = torch.where(~can | ~below, torch.zeros_like(starter), starter)
        if probe.ON:
            probe.hit("turbine.start_spooling", (phase == START) & can & below)
            probe.hit("turbine.start_to_run", (phase == START) & can & ~below)
            probe.hit("turbine.start_abort", (phase == START) & abort)
            probe.hit("turbine.start_no_n2", (phase == START) & ~can)
            probe.hit("turbine.spinup_to_off", (phase == SPINUP) & ~starter)
        # unreachable (kept for fidelity): FGTurbine.cpp Run() 268-269 only run for phase == tpRun, and lines 150/152 of
        # Calculate() already turned Cutoff and Starved into tpOff (see probe.UNREACHABLE)
        if probe.ON:
            probe.hit("turbine.run_to_off", (phase == RUN) & (cutoff | self.starved))

        # ---- tpStall
        sl_n1 = _seek(n1, JM.div(qbar, 10.0), 0.0, JM.div(n1, 10.0), dt)
        sl_n2 = _seek(n2, JM.div(qbar, 15.0), 0.0, JM.div(n2, 10.0), dt)
        clear = thr < 0.01
        if probe.ON:
            probe.hit("turbine.stall_cleared", (phase == STALL) & clear)

        # ---- tpSeize
        sz_n1 = _seek(n1, JM.div(qbar, 20.0), 0.0, JM.div(n1, 15.0), dt)
        sz_ff = torch.where(cutoff, z, torch.full_like(z, self.idle_ff))

        # ---- tpTrim (no state change except AugMethod 1's flag)
        n2_t = self.idle_n2 + thr * self.n2_f
        n2n_t = (n2_t - self.idle_n2) / self.n2_f
        t_thrust = (idlethrust + (milthrust * n2n_t * n2n_t)) * (1.0 - self.bleed)
        t_aug = self.aug
        if self.augmethod == 1:
            t_aug = (thr > 0.99) & (n2_t > 97.0)
        if self.augmented == 1 and self.augmethod < 2:
            t_thrust = torch.where(t_aug, self.max * maxlook, t_thrust)
        if self.augmethod == 2:
            t_thrust = torch.where(aug_cmd > 0.0, t_thrust + ((self.max * maxlook) - t_thrust) * torch.clamp(aug_cmd, max=1.0),
                                   t_thrust)
        if self.injected == 1 and inj_fn is not None:
            t_thrust = torch.where(self.injection, t_thrust * _t(inj_fn(get), qbar), t_thrust)

        # ---- select by phase
        is_ph = [(code, phase == code) for code in (RUN, OFF, SPINUP, START, STALL, SEIZE)]   # once, not per variable

        def sel(run, off, spin, start, stall, seize, trim):
            out = trim
            for (_, m), v in zip(is_ph, (run, off, spin, start, stall, seize)):
                out = torch.where(m, v, out)
            return out

        F, T = torch.zeros_like(running), torch.ones_like(running)
        self.n1 = sel(r_n1, o_n1, s_n1, st_n1, sl_n1, sz_n1, n1)
        self.n2 = sel(r_n2, o_n2, s_n2, st_n2, sl_n2, z, n2)
        self.ff = sel(r_ff, o_ff, z, st_ff, torch.full_like(z, self.idle_ff), sz_ff, ff)
        thrust = sel(r_thrust, z, z, z, z, z, t_thrust)
        self.running = sel(T, F, F, st_running, running, F, running)
        self.starter = sel(F, starter, starter, st_starter, starter, starter, starter)
        self.aug = sel(r_aug, F, self.aug, self.aug, self.aug, self.aug, t_aug)
        is_run, is_stall = is_ph[0][1], is_ph[4][1]
        self.n2norm = torch.where(is_run, r_n2norm, self.n2norm)
        self.ctsfc = torch.where(is_run, r_ctsfc, self.ctsfc)
        self.injection = torch.where(is_run, r_injection, self.injection)
        self.inj_timer = torch.where(is_run, r_timer, self.inj_timer)
        self.inj_water = torch.where(is_run, r_water, self.inj_water)
        self.stalled = torch.where(is_stall & clear, F, self.stalled)
        self.cutoff = cutoff
        self.phase = sel(r_phase, phase, s_phase, st_phase, torch.where(clear, RUN, STALL), phase, phase)
        return thrust

    def calc_fuel_need(self, dt):
        """FGTurbine::CalcFuelNeed (called by ConsumeFuel only when not starved)."""
        self.ff_rate_new = JM.div(self.ff, 3600.0)
        return self.ff_rate_new * dt

    def write(self, P, thrust):
        p = self.p
        P[p["n1"]], P[p["n2"]] = self.n1, self.n2
        if self.th is not None:
            self.th.write(P)
        P[p["thrust-lbs"]] = thrust
        P[p["fuel-flow-rate-pps"]] = self.ff_rate
        P[p["fuel-flow-rate-gph"]] = self.ff_rate * 3600 / self.fuel_density
        P[p["fuel-used-lbs"]] = self.fuel_used
        P[p["set-running"]] = self.running.to(torch.float64)
        P[p["stalled"]] = self.stalled.to(torch.float64)
        P[p["seized"]] = self.seized.to(torch.float64)
        P[p["tsfc"]] = self.ctsfc
        if self.injected:
            P[p["InjectionTimer"]] = self.inj_timer
            P[p["InjWaterNorm"]] = self.inj_water
            P[p["injection_cmd"]] = self.injection.to(torch.float64)


# ------------------------------------------------------------------------------------------------------- propulsion
class Propulsion:
    def __init__(self, ac, device=None):
        prop = ac.root.find("propulsion")
        self.tanks = [Tank(t, i) for i, t in enumerate(prop.findall("tank"))] if prop is not None else []
        fuel_density = 6.0
        for t in self.tanks:
            if t.type == "FUEL":
                fuel_density = t.density
        self.engines, self.thrusters, self.feeds = [], [], []
        for i, e in enumerate(ac.engines):
            tag = e["doc"].tag if e["doc"] is not None else None
            if tag == "turbine_engine":
                eng = Turbine(e["doc"], i, device)
                if e["thruster_doc"].tag == "propeller":
                    from gpufdm import piston
                    th = eng.th = piston.TurbineProp(e["thruster_el"], e["thruster_doc"], i, eng, device)
                else:
                    th = DirectThruster(e["thruster_el"], e["thruster_doc"], i)
            elif tag == "piston_engine":
                from gpufdm import piston
                th = piston.Propeller(e["thruster_el"], e["thruster_doc"], i, device)
                eng = piston.Piston(e["doc"], i, th, device)
            elif tag == "turboprop_engine":
                from gpufdm import piston, turboprop
                th = piston.Propeller(e["thruster_el"], e["thruster_doc"], i, device)
                eng = turboprop.TurboProp(e["doc"], i, th, device)
            elif tag == "electric_engine":
                from gpufdm import electric, piston
                th = piston.Propeller(e["thruster_el"], e["thruster_doc"], i, device) \
                    if e["thruster_doc"].tag == "propeller" else DirectThruster(e["thruster_el"], e["thruster_doc"], i)
                eng = electric.Electric(e["doc"], i, th, device)
            elif tag == "rocket_engine":
                from gpufdm import rocket
                th = rocket.Nozzle(e["thruster_el"], e["thruster_doc"], i)
                eng = rocket.Rocket(e["doc"], i, th, device)
            else:
                raise NotImplementedError(f"engine <{tag}> not ported")
            eng.fuel_density = fuel_density
            self.engines.append(eng)
            self.thrusters.append(th)
            self.feeds.append([int(float(f.text)) for f in e["el"].findall("feed")])
        self.refuel_rate = _num(prop, "refuel-rate", 6000.0, "LBS/MIN") if prop is not None else 6000.0
        self.dump_rate = _num(prop, "dump-rate", 0.0, "LBS/MIN") if prop is not None else 0.0
        self.pre = [Function(f, device) for f in prop.findall("function")
                    if f.get("type") in (None, "", "pre")] if prop is not None else []
        self.refuel = None
        self.dump = None
        self.active = -1 if len(self.engines) <= 1 else 1      # golden/driver.py writes active_engine = 1
        self.trim = False

    # -------------------------------------------------------------- state
    def state_refs(self):
        refs = [r for e in self.engines for r in e.state_refs()] + [r for t in self.thrusters for r in t.state_refs()]
        return refs + [(self, "contents"), (self, "refuel"), (self, "dump")]

    def reset_to_ic(self, P):
        like = P["aero/qbar-psf"]
        for e, th in zip(self.engines, self.thrusters):
            e.reset_to_ic(like)
            if th is not None and not isinstance(th, DirectThruster):
                th.reset_to_ic(like)
            e.after_reset(P)
        if self.tanks:
            self.contents = torch.stack([P[tank_prop(t.i, "contents-lbs")] for t in self.tanks], 1).clone()
        else:
            self.contents = torch.zeros(like.shape[0], 0, dtype=torch.float64, device=like.device)
        if self.refuel is None or self.refuel.shape != like.shape:
            self.refuel = torch.zeros_like(like, dtype=torch.bool)
        if self.dump is None or self.dump.shape != like.shape:
            self.dump = torch.zeros_like(like, dtype=torch.bool)

    def reset_from(self, P):
        """State from properties right after golden/driver.py's reset (a golden frame 0): every engine running
        (tpRun), dry. GetSteadyState left every seek converged, so the internal fuel flow sits at its target,
        max(dry thrust · TSFC, IdleFF) at the recorded N2 (the fuel-flow PROPERTY is not updated by that loop and
        cannot be used). Mid-flight seeding overrides it with the property (FDM.seed_from_golden)."""
        self.reset_to_ic(P)
        for e in self.engines:
            e.phase = torch.full_like(e.phase, RUN)
            e.running = torch.ones_like(e.running)
            e.cutoff = torch.zeros_like(e.cutoff)
            e.n1, e.n2 = P[e.p["n1"]].clone(), P[e.p["n2"]].clone()
            e.n2norm = JM.div(e.n2 - e.idle_n2, e.n2_f)
            e.ff_rate = P[e.p["fuel-flow-rate-pps"]].clone()
            get = e._get(P)
            idle = e.mil * _t(e.fn["IdleThrust"](get), e.n2)
            thrust = idle + (e.mil - idle) * _t(e.fn["MilThrust"](get), e.n2) * e.n2norm * e.n2norm
            e.ff = torch.clamp(thrust * e._tsfc(P, e.n2norm), min=e.idle_ff)
            e.fuel_used = P[e.p["fuel-used-lbs"]].clone() if e.p["fuel-used-lbs"] in P else e.fuel_used
            e.ctsfc = e._tsfc(P, e.n2norm)
        self._starve_flags(P)
        for e in self.engines:
            e.phase = torch.where(e.starved, OFF, e.phase)

    def set_starter(self, on=True):
        for e in self.engines:
            e.starter = torch.full_like(e.starter, bool(on))

    def _targets(self):
        """FGPropulsion::SetStarter / SetCutoff: every engine while active_engine is -1, else that one."""
        return self.engines if self.active < 0 else [self.engines[self.active]]

    def _tank_consts(self, device):
        key = str(device)
        cache = self.__dict__.setdefault("_tank_c", {})
        if key not in cache:
            cache[key] = tuple(torch.tensor([getattr(t, a) for t in self.tanks], dtype=torch.float64, device=device)
                               for a in ("capacity", "standpipe", "unusable"))
        return cache[key]

    def set_property(self, P, name, v, rows):
        """The side effects of writing a propulsion property (tied setters). v: [n] float64; rows: [n] bool.
        Returns True when the name was handled here (P is written by the caller in any case)."""
        on = v != 0.0
        if name == "propulsion/refuel":
            self.refuel = torch.where(rows, on, self.refuel)
        elif name == "propulsion/fuel_dump":
            self.dump = torch.where(rows, on, self.dump)
        elif name == "propulsion/starter_cmd":
            for e in self._targets():
                e.starter = torch.where(rows, on, e.starter)
        elif name == "propulsion/cutoff_cmd":
            for e in self._targets():
                e.cutoff = torch.where(rows, on, e.cutoff)
        elif name == "propulsion/active_engine":
            k = int(float(v[0]))
            self.active = k if 0 <= k < len(self.engines) else -1
        elif name == "propulsion/magneto_cmd":                  # FGPropulsion::SetMagnetos: piston engines only
            for e in self._targets():
                if hasattr(e, "magnetos"):
                    e.magnetos = torch.where(rows, torch.trunc(v).to(torch.long), e.magnetos)
        else:
            for e in self.engines:
                if e.set_prop(P, name, v, rows):
                    return True
            for t in self.tanks:
                if name == tank_prop(t.i, "contents-lbs"):          # FGTank::SetContents (capped)
                    c = self.contents.clone()
                    c[:, t.i] = torch.where(rows, torch.clamp(v, max=t.capacity), c[:, t.i])
                    self.contents = c
                    return True
            return False
        return True

    # -------------------------------------------------------------- fuel
    def _priorities(self, P):
        out = []
        for t in self.tanks:
            k = tank_prop(t.i, "priority")
            out.append(torch.trunc(P[k]).to(torch.long) if k in P else torch.ones_like(self.contents[:, 0], dtype=torch.long))
        return out

    def _feed_list(self, P, i, kind="FUEL"):
        """ConsumeFuel's search over the engine's feed tanks of one type: per row the lowest priority level with a
        selected tank holding usable fuel; returns (per feed entry: selected [N] bool, per row: number of selected
        entries)."""
        pri = self._priorities(P)
        n_t = len(self.tanks)
        feed = [k for k in self.feeds[i] if self.tanks[k].type == kind]
        like = self.contents[:, 0] if n_t else None
        if not feed or not n_t:
            return [], None
        has = [(self.contents[:, k] > self.tanks[k].unusable) & (pri[k] > 0) for k in feed]
        cur = torch.full_like(like, n_t + 1, dtype=torch.long)
        for h, k in zip(has, feed):
            cand = torch.where(h & (pri[k] <= n_t), pri[k], torch.full_like(cur, n_t + 1))
            cur = torch.minimum(cur, cand)
        sel = [h & (pri[k] == cur) for h, k in zip(has, feed)]
        count = sum(s.to(torch.long) for s in sel)
        if kind == "FUEL":
            if probe.ON:
                probe.hit("tanks.lower_priority_level", (cur > 1) & (count > 0))
                probe.hit("tanks.engine_starved", count == 0)
        else:
            if probe.ON:
                probe.hit("tanks.oxidizer_lower_priority_level", (cur > 1) & (count > 0))
                probe.hit("tanks.oxidizer_none", count == 0)
        return sel, count

    def _starved(self, P, i):
        """The Starved flag ConsumeFuel gives engine i, and the two feed lists (fuel, oxidizer)."""
        e = self.engines[i]
        fsel, fcount = self._feed_list(P, i, "FUEL")
        if fcount is None:
            fcount = torch.zeros_like(P["aero/qbar-psf"], dtype=torch.long)
        starved = fcount == 0
        osel, ocount = [], None
        if getattr(e, "is_rocket", False):
            osel, ocount = self._feed_list(P, i, "OXIDIZER")
            pri = self._priorities(P)
            ox_tanks = [k for k in self.feeds[i] if self.tanks[k].type == "OXIDIZER"]
            if ox_tanks:
                has_ox = torch.zeros_like(starved)
                for k in ox_tanks:
                    has_ox = has_ox | (pri[k] != 0)
                ox_starved = ~((ocount > 0) & (fcount > 0))
                if probe.ON:
                    probe.hit("tanks.oxidizer_starved", has_ox & ox_starved & ~starved)
                starved = starved | (has_ox & ox_starved)
        return starved, fsel, fcount, osel, ocount

    def _starve_flags(self, P):
        for i, e in enumerate(self.engines):
            e.starved = self._starved(P, i)[0]

    def _consume(self, P, i, dt):
        e = self.engines[i]
        starved, sel, count, osel, ocount = self._starved(P, i)
        e.starved = starved
        fuel_feed = [k for k in self.feeds[i] if self.tanks[k].type == "FUEL"]
        if not fuel_feed or not self.tanks:
            return
        burn = e.calc_fuel_need(dt)
        e.ff_rate = torch.where(starved, e.ff_rate, e.ff_rate_new)
        if getattr(e, "counts_fuel_used", True):
            e.fuel_used = torch.where(starved, e.fuel_used, e.fuel_used + burn)
        per = burn / torch.clamp(count, min=1).to(torch.float64)
        c = self.contents.clone()
        for s_, k in zip(sel, fuel_feed):
            c[:, k] = self._drain(c[:, k], per, s_ & ~starved, k)
        if getattr(e, "is_rocket", False):
            obt = e.calc_oxidizer_need(dt)
            oper = torch.zeros_like(obt) if ocount is None else \
                torch.where(ocount > 0, obt / torch.clamp(ocount, min=1).to(torch.float64), torch.zeros_like(obt))
            ox_feed = [k for k in self.feeds[i] if self.tanks[k].type == "OXIDIZER"]
            for s_, k in zip(osel, ox_feed):
                c[:, k] = self._drain(c[:, k], oper, s_ & ~starved, k)
            e.commit_consume(starved)
        self.contents = c

    def _drain(self, cur, per, go, k):
        """FGTank::Drain on the rows in `go`."""
        un = self.tanks[k].unusable
        drained = torch.where(cur - per >= un, cur - per, torch.where(cur > un, torch.full_like(cur, un), cur))
        if probe.ON:
            probe.hit("tanks.drained_to_unusable", go & (cur - per < un))
        return torch.where(go, drained, cur)

    # -------------------------------------------------------------- FGPropulsion::Run
    def step(self, P, dt):
        for f in self.pre:
            if f.name:
                P[f.name] = _t(f(lambda n: P[n]), P["aero/qbar-psf"])
        like = P["aero/qbar-psf"]
        F = [torch.zeros_like(like) for _ in range(3)]
        M = [torch.zeros_like(like) for _ in range(3)]
        for i, (e, th) in enumerate(zip(self.engines, self.thrusters)):
            tt = e.calculate(P, dt)
            thrust = tt if e.owns_thruster else th.calculate(P, tt)
            e.thrust = thrust
            if not e.owns_thruster:
                e.run_functions(P, e.post)
            if not self.trim:
                self._consume(P, i, dt)
            Fb, Mb = th.forces(P, thrust)
            F = [F[a] + Fb[a] for a in range(3)]
            M = [M[a] + Mb[a] for a in range(3)]
            e.write(P, thrust)
        self._write_totals(P, F, M, dt, refuel=True)
        self._write_flags(P)
        return P

    def _write_flags(self, P):
        """Tied getters: propulsion/refuel, fuel_dump, starter_cmd and cutoff_cmd (AND over the target engines)."""
        P["propulsion/refuel"] = self.refuel.to(torch.float64)
        P["propulsion/fuel_dump"] = self.dump.to(torch.float64)
        if self.engines:
            tg = self._targets()
            st = tg[0].starter
            for e in tg[1:]:
                st = st & e.starter
            P["propulsion/starter_cmd"] = st.to(torch.float64)
            turb = [e for e in tg if hasattr(e, "cutoff")]
            if turb:
                co = turb[0].cutoff
                for e in turb[1:]:
                    co = co & e.cutoff
                P["propulsion/cutoff_cmd"] = co.to(torch.float64)
            P["propulsion/active_engine"] = torch.full_like(P["propulsion/refuel"], float(self.active))

    def _write_totals(self, P, F, M, dt, refuel):
        for a, ax in enumerate("xyz"):
            P[f"forces/fb{ax}-prop-lbs"] = F[a]
        for a, ax in enumerate("lmn"):
            P[f"moments/{ax}-prop-lbsft"] = M[a]
        if not self.tanks:
            P["propulsion/total-fuel-lbs"] = torch.zeros_like(F[0])
            P["propulsion/total-oxidizer-lbs"] = torch.zeros_like(F[0])
            return
        # tank Calculate (external flow; temperature has no property) then the total, before DoRefuel
        c = self.contents
        cap, std, un_all = self._tank_consts(c.device)       # built in the eager warm-up: a host→device copy cannot be captured
        drained_last = torch.zeros_like(c, dtype=torch.bool)
        for t in self.tanks:
            k = tank_prop(t.i, "external-flow-rate-pps")
            if k in P:
                flow = P[k]
                cur = c[:, t.i]
                un = t.unusable
                dr = cur - (-flow * dt)
                drained = torch.where(dr >= un, dr, torch.where(cur > un, torch.full_like(cur, un), cur))
                filled = torch.minimum(cur + flow * dt, torch.full_like(cur, t.capacity))
                c = c.clone()
                c[:, t.i] = torch.where(flow < 0.0, drained, filled)
                drained_last[:, t.i] = flow < 0.0
                if probe.ON:
                    probe.hit("tanks.external_drain", flow < 0.0)
                    probe.hit("tanks.external_fill", flow > 0.0)
        self.contents = c
        total, total_ox = 0.0, 0.0
        for t in self.tanks:
            if t.type == "FUEL":
                total = total + c[:, t.i]
            else:
                total_ox = total_ox + c[:, t.i]
        P["propulsion/total-fuel-lbs"] = total if torch.is_tensor(total) else torch.zeros_like(F[0])
        P["propulsion/total-oxidizer-lbs"] = total_ox if torch.is_tensor(total_ox) else torch.zeros_like(F[0])
        if refuel and self.refuel is not None:
            pct = c / cap * 100.0                       # PctFull as FGTank::Fill (tank Calculate) leaves it
            notfull = pct < 99.99
            fill = (self.refuel_rate / 60.0 * dt) / torch.clamp(notfull.sum(1), min=1).to(torch.float64)
            filled = torch.minimum(c + fill[:, None], cap.expand_as(c))
            if probe.ON:
                probe.hit("tanks.refuel", self.refuel[:, None] & notfull)
                probe.hit("tanks.refuel_capped", self.refuel[:, None] & notfull & (c + fill[:, None] > cap))
            c = torch.where(self.refuel[:, None] & notfull, filled, c)
            drained_last = drained_last & ~(self.refuel[:, None] & notfull)
            self.contents = c
        if self.dump is not None and self.dump_rate:
            # DumpFuel: dump_rate / 60 · dt split over the tanks above their standpipe, Transfer(i, -1) = Drain
            un = un_all
            above = c > std
            n = above.sum(1)
            per = (self.dump_rate / 60.0 * dt / torch.clamp(n, min=1).to(torch.float64))[:, None]
            drained = torch.where(c - per >= un, c - per, torch.where(c > un, un.expand_as(c), c))
            go = self.dump[:, None] & above & (n[:, None] > 0)
            if probe.ON:
                probe.hit("tanks.dump", go)
            c = torch.where(go, drained, c)
            drained_last = drained_last | go
            self.contents = c
        for t in self.tanks:
            c_t = self.contents[:, t.i]
            P[tank_prop(t.i, "contents-lbs")] = c_t
            # PctFull: FGTank::Fill (tank Calculate's Fill(0), refuel) computes Contents/Capacity*100, Drain
            # (fuel dump, a negative external flow) 100*Contents/Capacity: whichever ran last this frame
            P[tank_prop(t.i, "pct-full")] = torch.where(drained_last[:, t.i], 100.0 * c_t / t.capacity,
                                                         c_t / t.capacity * 100.0)
            # CalculateInertias runs after every Drain / Fill / SetContents: the tank's own inertia is a function of
            # its current contents (the properties are tied to the members)
            for ax, v in zip("xyz", t.inertia(c_t)):
                P[tank_prop(t.i, f"local-i{ax}{ax}-slug_ft2")] = v if torch.is_tensor(v) else torch.full_like(c_t, v)

    # -------------------------------------------------------------- set-running
    def init_running(self, P, dt_last):
        """FGPropulsion::InitRunning(-1): per engine SetEngineRunning (in.ThrottleCmd = in.ThrottlePos = 1, FCS
        mixture cmd/pos = 1) and FGTurbine::InitRunning (Cutoff off, Running on, N1/N2 from the member ThrottlePos,
        one Calculate with the propulsion input dt of the last frame: SuspendIntegration does not reach it), then
        GetSteadyState: trim flag on, every engine time-marched with dt = 0.5 s until its thrust changes by less than
        1e-4 lbs for more than 120 consecutive steps (at most 6000), forces and moments re-summed. ConsumeFuel never
        runs, so tanks and the fuel-flow property keep their values."""
        like = P["aero/qbar-psf"]
        for i, e in enumerate(self.engines):
            P[indexed("fcs/mixture-cmd-norm", i)] = torch.ones_like(like)
            P[indexed("fcs/mixture-pos-norm", i)] = torch.ones_like(like)
        for e, th in zip(self.engines, self.thrusters):
            e.init_running(P, dt_last, th)
        self.trim = True
        F = [torch.zeros_like(like) for _ in range(3)]
        M = [torch.zeros_like(like) for _ in range(3)]
        current = torch.zeros_like(like)        # currentThrust / lastThrust are not reset between engines
        for i, (e, th) in enumerate(zip(self.engines, self.thrusters)):
            count = torch.zeros_like(like, dtype=torch.long)
            active = torch.ones_like(like, dtype=torch.bool)
            refs = e.state_refs() + th.state_refs()
            j = 0
            while j < 6000 and bool(active.any()):
                saved = [getattr(o, a) for o, a in refs]
                tt = e.calculate(P, 0.5, thr_override=1.0)
                thrust = tt if e.owns_thruster else th.calculate(P, tt)
                e.thrust = thrust
                last, current = current, torch.where(active, thrust, current)
                steady_step = (last - current).abs() < 0.0001
                count = torch.where(active, torch.where(steady_step, count + 1, torch.zeros_like(count)), count)
                for (o, a), v0 in zip(refs, saved):     # rows already steady keep their state
                    setattr(o, a, torch.where(active, getattr(o, a), v0))
                active = active & ~(count > 120)
                j += 1
            e.steady_done()
            Fb, Mb = th.forces(P, e.thrust)
            F = [F[a] + Fb[a] for a in range(3)]
            M = [M[a] + Mb[a] for a in range(3)]
            e.write(P, e.thrust)
        self.trim = False
        for a, ax in enumerate("xyz"):
            P[f"forces/fb{ax}-prop-lbs"] = F[a]
        for a, ax in enumerate("lmn"):
            P[f"moments/{ax}-prop-lbsft"] = M[a]
