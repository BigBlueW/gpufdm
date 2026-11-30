"""FGRocket + FGNozzle (JSBSim 1.3.1), batched: liquid rockets (Isp x propellant flow, flame-out below the minimum
throttle) and solid motors (a thrust table over the propellant burned, started when the throttle reaches 1).

    th = Nozzle(thruster_el, nozzle_doc, i)
    eng = Rocket(engine_doc, i, th, device)             # <rocket_engine>
    eng.calculate(P, dt)                                # FGRocket::Calculate (it runs Thruster->Calculate)

FGRocket::Calculate does nothing while the integration is suspended (the two dt = 0 passes of RunIC). The fuel and
oxidizer the engine burns are decided in FGPropulsion::ConsumeFuel (CalcFuelNeed / CalcOxidizerNeed, after
Calculate): they set the flow rates and the propellant expended that the next Calculate turns into thrust.

Properties written (engine 0 without [0]): propulsion/engine/{total-impulse, total-vac-impulse, vacuum-thrust_lbs,
set-running, thrust-lbs, fuel-flow-rate-pps, fuel-flow-rate-gph, fuel-used-lbs, oxi-flow-rate-pps,
mixture-ratio, isp} (a solid motor has them too).
"""
import math

import torch

from gpufdm import jsbmath as JM
from gpufdm import probe
from gpufdm.piston import InternalTable
from gpufdm.propulsion import DirectThruster, _num, _t, _triplet, eng_prop, thruster_matrix
from gpufdm.props import indexed
from gpufdm.xmlfn import Function


class Nozzle(DirectThruster):
    """FGNozzle: Thrust = max(0, vacuum thrust - ambient pressure x exit area); forces as any fixed thruster."""

    def __init__(self, thruster_el, doc, i):
        assert doc.tag == "nozzle", f"thruster <{doc.tag}> not ported here"
        self.i = i
        self.loc = _triplet(thruster_el.find("location"))
        self.mT, from_orient = thruster_matrix(thruster_el)
        self.has_reverser = False                      # only a <direct> thruster has the reverser-angle property
        self.reverser = eng_prop(i, "reverser-angle-rad")
        self.rpy = _triplet(thruster_el.find("orient"), "RAD") if from_orient else None
        self.pitch_name, self.yaw_name = eng_prop(i, "pitch-angle-rad"), eng_prop(i, "yaw-angle-rad")
        assert doc.find("area") is not None, "nozzle exit area must be given"
        self.area = _num(doc, "area", None, "FT2")

    def calculate(self, P, vac):
        x = vac - P["atmosphere/P-psf"] * self.area
        return torch.where(0.0 < x, x, torch.zeros_like(x))        # std::max(0.0, x): NaN -> 0


class Rocket:
    STATE = ("starved", "flameout", "pct", "vac", "burn_time", "tpe", "pfr", "fuel_exp", "oxi_exp", "ff_rate",
             "oxi_rate", "it", "itvac", "isp", "mxr", "thr_var", "isp_var", "thrust")
    owns_thruster = True
    is_rocket = True
    counts_fuel_used = False                           # FGRocket::CalcFuelNeed does not add to FuelUsedLbs

    def __init__(self, e, i, th, device=None):
        self.i = i
        self.th = th
        self.device = device
        isp_el = e.find("isp")
        assert isp_el is not None, "Specific Impulse <isp> must be specified for a rocket engine"
        self.isp_fn = None
        self.isp0 = 0.0
        fn = isp_el.find("function")
        if fn is not None:
            self.isp_fn = Function(fn, device, prefix=i)
        else:
            self.isp0 = _num(e, "isp", None)
        self.buildup = _num(e, "builduptime", 0.0)
        self.max_thr = _num(e, "maxthrottle", 1.0)
        self.min_thr = _num(e, "minthrottle", 0.0)
        sl_fuel = sl_oxi = prop_flow = mxr = 0.0
        if e.find("slfuelflowmax") is not None:
            sl_fuel = _num(e, "slfuelflowmax", None, "LBS/SEC")
            if e.find("sloxiflowmax") is not None:
                sl_oxi = _num(e, "sloxiflowmax", None, "LBS/SEC")
            prop_flow = sl_oxi + sl_fuel
            mxr = sl_oxi / sl_fuel
        elif e.find("propflowmax") is not None:
            prop_flow = _num(e, "propflowmax", None, "LBS/SEC")
            if e.find("mixtureratio") is not None:
                mxr = _num(e, "mixtureratio", None)
        self.prop_flow, self.mxr0 = prop_flow, mxr
        self.sl_fuel0, self.sl_oxi0 = sl_fuel, sl_oxi
        self.table = None
        self.thr_var0 = self.isp_var0 = 0.0
        tt = e.find("thrust_table")
        if tt is not None:
            self.table = InternalTable(tt, device)
            v = e.find("variation")
            if v is not None:
                self.thr_var0 = _num(v, "thrust", 0.0)
                self.isp_var0 = _num(v, "total_isp", 0.0)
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
        self.thr_name = indexed("fcs/throttle-pos-norm", i)
        keys = ["thrust-lbs", "total-impulse", "total-vac-impulse", "vacuum-thrust_lbs", "set-running", "fuel-flow-rate-pps",
                "fuel-flow-rate-gph", "fuel-used-lbs"]
        # bindmodel() runs in the constructor before the thrust table is read: a solid motor gets the liquid
        # engine's properties too, and never thrust-variation_pct / total-isp-variation_pct
        keys += ["oxi-flow-rate-pps", "mixture-ratio", "isp"]
        self.p = {k: eng_prop(i, k) for k in keys}
        self.fuel_density = 6.02

    # -------------------------------------------------------------- state
    def state_refs(self):
        return [(self, a) for a in Rocket.STATE]

    def steady_done(self):
        pass

    def reset_to_ic(self, like):
        z = torch.zeros_like(like)
        self.starved = torch.zeros_like(like, dtype=torch.bool)
        self.flameout = torch.zeros_like(like, dtype=torch.bool)
        self.pct, self.vac, self.burn_time, self.tpe, self.pfr = (z.clone() for _ in range(5))
        self.fuel_exp, self.oxi_exp, self.ff_rate, self.oxi_rate = (z.clone() for _ in range(4))
        self.it, self.itvac, self.thrust = z.clone(), z.clone(), z.clone()
        self.isp = torch.full_like(like, self.isp0)
        self.mxr = torch.full_like(like, self.mxr0)
        self.thr_var = torch.full_like(like, self.thr_var0)
        self.isp_var = torch.full_like(like, self.isp_var0)
        # fuel / oxidizer used (FuelUsedLbs is never touched by FGRocket); Running is never set
        self.fuel_used = z.clone()
        self.running = torch.zeros_like(self.starved)
        self.starter = torch.zeros_like(self.starved)

    def after_reset(self, P):
        pass

    def run_functions(self, P, fns):
        for f in fns:
            if f.name:
                P[f.name] = _t(f(lambda n: P[n]), P["aero/qbar-psf"])

    def set_prop(self, P, name, v, rows):
        p = self.p
        if name == p["set-running"]:
            self.running = torch.where(rows, v != 0.0, self.running)
        elif name == p.get("mixture-ratio"):
            self.mxr = torch.where(rows, v, self.mxr)
        elif name == p.get("isp"):
            self.isp = torch.where(rows, v, self.isp)
        else:
            return self.th.set_prop(P, name, v, rows) if hasattr(self.th, "set_prop") else False
        return True

    def init_running(self, P, dt_last, th):
        pass                                          # FGEngine::InitRunning: nothing

    # -------------------------------------------------------------- ConsumeFuel hooks
    def calc_fuel_need(self, dt):
        """FGRocket::CalcFuelNeed: sets the flow rate and the amount; ConsumeFuel calls it when not starved."""
        if self.table is not None:
            ff = self.vac / self.isp
            ff = ff / (1 + self.isp_var)
        else:
            sl = JM.rdiv(self.prop_flow, 1 + self.mxr)
            ff = sl * self.pct
        self.ff_rate_new = ff
        self.fuel_exp_new = ff * dt
        return self.fuel_exp_new

    def calc_oxidizer_need(self, dt):
        sl = (self.prop_flow * self.mxr) / (1 + self.mxr)
        rate = sl * self.pct
        self.oxi_rate_new = rate
        self.oxi_exp_new = rate * dt
        return self.oxi_exp_new

    def commit_consume(self, starved):
        """The members CalcFuelNeed / CalcOxidizerNeed set only when ConsumeFuel got as far as calling them."""
        self.fuel_exp = torch.where(starved, self.fuel_exp, self.fuel_exp_new)
        self.oxi_rate = torch.where(starved, self.oxi_rate, self.oxi_rate_new)
        self.oxi_exp = torch.where(starved, self.oxi_exp, self.oxi_exp_new)

    # -------------------------------------------------------------- FGRocket::Calculate
    def calculate(self, P, dt, thr_override=None):
        th = self.th
        like = P["aero/qbar-psf"]
        if dt == 0:                                    # FDMExec->IntegrationSuspended()
            self.write(P, None)
            return self.thrust
        get = lambda n: P[n]
        self.run_functions(P, self.pre)
        thr = P[self.thr_name] if thr_override is None else _t(thr_override, like)
        spent = self.fuel_exp + self.oxi_exp
        self.pfr = JM.div(spent, dt)
        self.tpe = self.tpe + spent
        if self.isp_fn is not None:
            self.isp = _t(self.isp_fn(get), like)
        zero = torch.zeros_like(like)
        if self.table is not None:
            go = ((thr == 1.0) | (self.burn_time > 0.0)) & ~self.starved
            if probe.ON:
                probe.hit("rocket.solid_burning", go)
            vac = self.table.get(self.tpe) * (self.thr_var + 1) * (self.isp_var + 1)
            if self.buildup > 0.0:
                ramp = (self.burn_time <= self.buildup)
                if probe.ON:
                    probe.hit("rocket.solid_buildup", go & ramp)
                vac = torch.where(ramp, vac * torch.sin(JM.div(JM.div(self.burn_time, self.buildup) * math.pi, 2.0)), vac)
            self.burn_time = torch.where(go, self.burn_time + dt, self.burn_time)
            self.vac = torch.where(go, vac, zero)
        else:
            bad = (thr < self.min_thr) | self.starved
            if probe.ON:
                probe.hit("rocket.flameout", bad)
            self.pct = torch.where(bad, zero, thr)
            self.flameout = bad
            self.vac = torch.where(bad, zero, self.isp * self.pfr)
        thrust = th.calculate(P, self.vac)
        self.thrust = thrust
        self.it = self.it + thrust * dt
        self.itvac = self.itvac + self.vac * dt
        self.write(P, None)
        self.run_functions(P, self.post)
        return thrust

    def write(self, P, thrust):
        p = self.p
        P[p["thrust-lbs"]] = self.thrust
        P[p["total-impulse"]] = self.it
        P[p["total-vac-impulse"]] = self.itvac
        P[p["vacuum-thrust_lbs"]] = self.vac
        P[p["set-running"]] = self.running.to(torch.float64)
        P[p["fuel-flow-rate-pps"]] = self.ff_rate
        P[p["fuel-flow-rate-gph"]] = JM.div(self.ff_rate * 3600, self.fuel_density)
        P[p["fuel-used-lbs"]] = self.fuel_used
        P[p["oxi-flow-rate-pps"]] = self.oxi_rate
        P[p["mixture-ratio"]] = self.mxr
        P[p["isp"]] = self.isp
