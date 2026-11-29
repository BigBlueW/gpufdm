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

Engine properties (engine 0 without [0]): propulsion/engine[i]/{n1, n2, thrust-lbs, fuel-flow-rate-pps,
fuel-flow-rate-gph, fuel-used-lbs, set-running, stalled, seized, tsfc, atsfc, injection_cmd, InjectionTimer,
InjWaterNorm} and the engine functions (propulsion/engine[i]/IdleThrust ...). Tanks: propulsion/tank[i]/{contents-lbs,
pct-full}. Totals: propulsion/total-fuel-lbs, forces/fb{x,y,z}-prop-lbs, moments/{l,m,n}-prop-lbsft.
"""
import math

import torch

from gpufdm import jsbmath as JM
from gpufdm.props import canon, indexed
from gpufdm.xmlfn import Function

IN2FT = 1.0 / 12.0
LBTOSLUG = 1.0 / 32.174049
ENGINES = {"turbine_engine"}
THRUSTERS = {"direct"}

OFF, RUN, SPINUP, START, STALL, SEIZE, TRIM = range(7)
_UNITS = {"IN": 1.0, "FT": 12.0, "M": 1.0 / 0.0254, "LBS": 1.0, "KG": 2.20462262185, "GAL": 1.0, "RAD": 1.0,
          "DEG": math.pi / 180.0, "LBS/GAL": 1.0, "LBS/MIN": 1.0}


def tank_prop(i, leaf):
    """JSBSim names the first of an indexed property without [0]: propulsion/tank/..., propulsion/tank[1]/..."""
    return f"{indexed('propulsion/tank', i)}/{leaf}"


def eng_prop(i, leaf):
    return f"{indexed('propulsion/engine', i)}/{leaf}"


def _num(el, tag, default, unit=None):
    """FindElementValueAsNumber[ConvertTo]: only the unit conversions these files use."""
    e = el.find(tag)
    if e is None:
        return default
    v = float(e.text)
    u = e.get("unit")
    if u is not None and unit is not None and u != unit:
        if (u, unit) == ("KG", "LBS"):
            return v * 2.20462262185
        if (u, unit) == ("LBS/MIN", "LBS/MIN"):
            return v
        raise NotImplementedError(f"unit {u} -> {unit} for <{tag}>")
    return v


def _triplet(el, unit="IN"):
    if el is None:
        return [0.0, 0.0, 0.0]
    u = el.get("unit", unit)
    if u == unit:
        f = 1.0
    elif (u, unit) == ("DEG", "RAD"):
        f = math.pi / 180.0
    elif (u, unit) == ("M", "IN"):
        f = 1.0 / 0.0254
    elif (u, unit) == ("FT", "IN"):
        f = 12.0
    else:
        raise NotImplementedError(f"unit {u} -> {unit}")
    out = []
    for k in ("x", "y", "z") if unit != "RAD" else ("roll", "pitch", "yaw"):
        e = el.find(k)
        out.append(0.0 if e is None else float(e.text) * f)
    return out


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
        assert self.type == "FUEL", f"tank type {self.type} not ported"
        assert el.find("grain_config") is None, "solid propellant grain not ported"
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
        self.density = density
        self.unusable = unusable_vol * density

    def xyz(self, contents):
        """GetXYZ: drain + (Contents/Capacity)·(location − drain), per axis."""
        f = contents / self.capacity
        return [self.drain[a] + f * (self.loc[a] - self.drain[a]) for a in range(3)]

    def inertia(self, contents):
        """CalculateInertias, liquid ('shrinking snowball'): 0 without a radius."""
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
class DirectThruster:
    """FGThruster (direct) + FGForce with the custom transform built from <orient> (or <pointing>)."""

    def __init__(self, thruster_el, doc, i):
        assert doc.tag == "direct", f"thruster <{doc.tag}> not ported"
        self.i = i
        self.loc = _triplet(thruster_el.find("location"))
        pt = thruster_el.find("pointing")
        if pt is not None:
            p = _triplet(pt)
            self.mT = [[p[0], 0.0, 0.0], [p[1], 0.0, 0.0], [p[2], 0.0, 0.0]]
            self.has_reverser = False
        else:
            r, p, y = _triplet(thruster_el.find("orient"), "RAD")
            cp, sp, cr, sr, cy, sy = math.cos(p), math.sin(p), math.cos(r), math.sin(r), math.cos(y), math.sin(y)
            srsp, crcy, crsy = sr * sp, cr * cy, cr * sy
            self.mT = [[cp * cy, srsp * cy - crsy, crcy * sp + sr * sy],
                       [cp * sy, srsp * sy + crcy, crsy * sp - sr * cy],
                       [-sp, sr * cp, cr * cp]]
            self.has_reverser = True
        self.reverser = eng_prop(i, "reverser-angle-rad")

    def calculate(self, P, tt):
        """FGThruster::Calculate: Thrust = cos(ReverserAngle)·tt."""
        rev = P[self.reverser] if (self.has_reverser and self.reverser in P) else torch.zeros_like(tt)
        return torch.cos(rev) * tt

    def forces(self, P, thrust):
        """FGForce::GetBodyForces with vFn = (Thrust, 0, 0), vMn = 0: (vFb, vM about the CG)."""
        z = torch.zeros_like(thrust)
        Fn = [thrust, z, z]
        M = self.mT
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
        phase = torch.where(~running & cutoff & starter & (phase == OFF), SPINUP, phase)
        phase = torch.where((starter | (qbar > 30.0)) & ~running & ~cutoff & (n2 > 15.0), START, phase)
        phase = torch.where(cutoff & (phase != SPINUP), OFF, phase)
        if dt == 0:
            phase = torch.full_like(phase, TRIM)
        phase = torch.where(self.starved, OFF, phase)
        phase = torch.where(self.stalled, STALL, phase)
        phase = torch.where(self.seized, SEIZE, phase)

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
        ff_dry = torch.clamp(_seek(ff, r_thrust * c_tsfc, 1000.0, 10000.0, dt), min=self.idle_ff)
        r_ff = torch.where(dry, ff_dry, ff)
        r_thrust = torch.where(dry, r_thrust * (1.0 - self.bleed), r_thrust)
        r_aug = self.aug
        if self.augmethod == 1:
            r_aug = (thr > 0.99) & (r_n2 > 97.0)
        if self.augmented == 1 and self.augmethod < 2:
            ab = r_aug
            t_ab = maxlook * self.max
            r_thrust = torch.where(ab, t_ab, r_thrust)
            r_ff = torch.where(ab, _seek(r_ff, t_ab * self._atsfc(P, qbar), 5000.0, 10000.0, dt), r_ff)
        if self.augmethod == 2:
            on = aug_cmd > 0.0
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

        # ---- tpStall
        sl_n1 = _seek(n1, JM.div(qbar, 10.0), 0.0, JM.div(n1, 10.0), dt)
        sl_n2 = _seek(n2, JM.div(qbar, 15.0), 0.0, JM.div(n2, 10.0), dt)
        clear = thr < 0.01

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
        def sel(run, off, spin, start, stall, seize, trim):
            out = trim
            for code, v in ((RUN, run), (OFF, off), (SPINUP, spin), (START, start), (STALL, stall), (SEIZE, seize)):
                out = torch.where(phase == code, v, out)
            return out

        F, T = torch.zeros_like(running), torch.ones_like(running)
        self.n1 = sel(r_n1, o_n1, s_n1, st_n1, sl_n1, sz_n1, n1)
        self.n2 = sel(r_n2, o_n2, s_n2, st_n2, sl_n2, z, n2)
        self.ff = sel(r_ff, o_ff, z, st_ff, torch.full_like(z, self.idle_ff), sz_ff, ff)
        thrust = sel(r_thrust, z, z, z, z, z, t_thrust)
        self.running = sel(T, F, F, st_running, running, F, running)
        self.starter = sel(F, starter, starter, st_starter, starter, starter, starter)
        self.aug = sel(r_aug, F, self.aug, self.aug, self.aug, self.aug, t_aug)
        self.n2norm = torch.where(phase == RUN, r_n2norm, self.n2norm)
        self.ctsfc = torch.where(phase == RUN, r_ctsfc, self.ctsfc)
        self.injection = torch.where(phase == RUN, r_injection, self.injection)
        self.inj_timer = torch.where(phase == RUN, r_timer, self.inj_timer)
        self.inj_water = torch.where(phase == RUN, r_water, self.inj_water)
        self.stalled = torch.where((phase == STALL) & clear, F, self.stalled)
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
            fuel_density = t.density
        self.engines, self.thrusters, self.feeds = [], [], []
        for i, e in enumerate(ac.engines):
            tag = e["doc"].tag if e["doc"] is not None else None
            if tag != "turbine_engine":
                raise NotImplementedError(f"engine <{tag}> not ported")
            eng = Turbine(e["doc"], i, device)
            eng.fuel_density = fuel_density
            self.engines.append(eng)
            self.thrusters.append(DirectThruster(e["thruster_el"], e["thruster_doc"], i))
            self.feeds.append([int(float(f.text)) for f in e["el"].findall("feed")])
        self.refuel_rate = _num(prop, "refuel-rate", 6000.0, "LBS/MIN") if prop is not None else 6000.0
        self.dump_rate = _num(prop, "dump-rate", 0.0, "LBS/MIN") if prop is not None else 0.0
        self.pre = [Function(f, device) for f in prop.findall("function")
                    if f.get("type") in (None, "", "pre")] if prop is not None else []
        self.refuel = None
        self.trim = False

    # -------------------------------------------------------------- state
    def state_refs(self):
        refs = [(e, a) for e in self.engines for a in Turbine.STATE]
        return refs + [(self, "contents"), (self, "refuel")]

    def reset_to_ic(self, P):
        like = P["aero/qbar-psf"]
        for e in self.engines:
            e.reset_to_ic(like)
            # ResetToIC: correctedTSFC = TSFC->GetValue() with the load-time inputs: the loaded property value
            e.ctsfc = P[e.p["tsfc"]].clone() if e.p["tsfc"] in P else e._tsfc(P, torch.zeros_like(like))
        if self.tanks:
            self.contents = torch.stack([P[tank_prop(t.i, "contents-lbs")] for t in self.tanks], 1).clone()
        else:
            self.contents = torch.zeros(like.shape[0], 0, dtype=torch.float64, device=like.device)
        if self.refuel is None or self.refuel.shape != like.shape:
            self.refuel = torch.zeros_like(like, dtype=torch.bool)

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

    # -------------------------------------------------------------- fuel
    def _priorities(self, P):
        out = []
        for t in self.tanks:
            k = tank_prop(t.i, "priority")
            out.append(torch.trunc(P[k]).to(torch.long) if k in P else torch.ones_like(self.contents[:, 0], dtype=torch.long))
        return out

    def _feed_list(self, P, i):
        """ConsumeFuel's search: per row the lowest priority level with a fed tank holding usable fuel;
        returns (per feed entry: selected [N] bool, per row: number of selected entries)."""
        pri = self._priorities(P)
        n_t = len(self.tanks)
        feed = self.feeds[i]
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
        return sel, count

    def _starve_flags(self, P):
        for i, e in enumerate(self.engines):
            sel, count = self._feed_list(P, i)
            e.starved = torch.ones_like(e.running) if count is None else (count == 0)

    def _consume(self, P, i, dt):
        e = self.engines[i]
        sel, count = self._feed_list(P, i)
        starved = torch.ones_like(e.running) if count is None else (count == 0)
        e.starved = starved
        if count is None:
            return
        burn = e.calc_fuel_need(dt)
        e.ff_rate = torch.where(starved, e.ff_rate, e.ff_rate_new)
        e.fuel_used = torch.where(starved, e.fuel_used, e.fuel_used + burn)
        per = burn / torch.clamp(count, min=1).to(torch.float64)
        c = self.contents.clone()
        for s, k in zip(sel, self.feeds[i]):
            un = self.tanks[k].unusable
            cur = c[:, k]
            drained = torch.where(cur - per >= un, cur - per, torch.where(cur > un, torch.full_like(cur, un), cur))
            c[:, k] = torch.where(s & ~starved, drained, cur)
        self.contents = c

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
            thrust = th.calculate(P, tt)
            e.thrust = thrust
            e.run_functions(P, e.post)
            if not self.trim:
                self._consume(P, i, dt)
            Fb, Mb = th.forces(P, thrust)
            F = [F[a] + Fb[a] for a in range(3)]
            M = [M[a] + Mb[a] for a in range(3)]
            e.write(P, thrust)
        self._write_totals(P, F, M, dt, refuel=True)
        return P

    def _write_totals(self, P, F, M, dt, refuel):
        for a, ax in enumerate("xyz"):
            P[f"forces/fb{ax}-prop-lbs"] = F[a]
        for a, ax in enumerate("lmn"):
            P[f"moments/{ax}-prop-lbsft"] = M[a]
        if not self.tanks:
            P["propulsion/total-fuel-lbs"] = torch.zeros_like(F[0])
            return
        # tank Calculate (external flow; temperature has no property) then the total, before DoRefuel
        c = self.contents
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
        self.contents = c
        total = 0.0
        for t in self.tanks:
            total = total + c[:, t.i]
        P["propulsion/total-fuel-lbs"] = total
        if refuel and self.refuel is not None:
            cap = torch.tensor([t.capacity for t in self.tanks], dtype=torch.float64, device=c.device)
            pct = c / cap * 100.0                       # PctFull as FGTank::Fill (tank Calculate) leaves it
            notfull = pct < 99.99
            fill = (self.refuel_rate / 60.0 * dt) / torch.clamp(notfull.sum(1), min=1).to(torch.float64)
            filled = torch.minimum(c + fill[:, None], cap.expand_as(c))
            c = torch.where(self.refuel[:, None] & notfull, filled, c)
            self.contents = c
        for t in self.tanks:
            P[tank_prop(t.i, "contents-lbs")] = self.contents[:, t.i]
            P[tank_prop(t.i, "pct-full")] = self.contents[:, t.i] / t.capacity * 100.0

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
        for i, (e, th) in enumerate(zip(self.engines, self.thrusters)):
            e.cutoff = torch.zeros_like(e.cutoff)
            e.running = torch.ones_like(e.running)
            e.n2 = e.idle_n2 + e.thr_pos * e.n2_f
            e.n1 = e.idle_n1 + e.thr_pos * e.n1_f
            e.thrust = th.calculate(P, e.calculate(P, dt_last, thr_override=1.0))
            e.phase = torch.full_like(e.phase, RUN)
        self.trim = True
        F = [torch.zeros_like(like) for _ in range(3)]
        M = [torch.zeros_like(like) for _ in range(3)]
        current = torch.zeros_like(like)        # currentThrust / lastThrust are not reset between engines
        for i, (e, th) in enumerate(zip(self.engines, self.thrusters)):
            count = torch.zeros_like(like, dtype=torch.long)
            active = torch.ones_like(like, dtype=torch.bool)
            saved = {}
            j = 0
            while j < 6000 and bool(active.any()):
                saved = {a: getattr(e, a) for a in Turbine.STATE}
                tt = e.calculate(P, 0.5, thr_override=1.0)
                thrust = th.calculate(P, tt)
                e.thrust = thrust
                last, current = current, torch.where(active, thrust, current)
                steady_step = (last - current).abs() < 0.0001
                count = torch.where(active, torch.where(steady_step, count + 1, torch.zeros_like(count)), count)
                for a in Turbine.STATE:                 # rows already steady keep their state
                    v = getattr(e, a)
                    setattr(e, a, torch.where(active, v, saved[a]))
                active = active & ~(count > 120)
                j += 1
            Fb, Mb = th.forces(P, e.thrust)
            F = [F[a] + Fb[a] for a in range(3)]
            M = [M[a] + Mb[a] for a in range(3)]
            e.write(P, e.thrust)
        self.trim = False
        for a, ax in enumerate("xyz"):
            P[f"forces/fb{ax}-prop-lbs"] = F[a]
        for a, ax in enumerate("lmn"):
            P[f"moments/{ax}-prop-lbsft"] = M[a]
