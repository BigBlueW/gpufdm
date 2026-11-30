"""FGElectric (JSBSim 1.3.1), batched: an electric motor, power = <power> x throttle, driving a propeller (or a direct
thruster).

    eng = Electric(engine_doc, i, th, device)           # <electric_engine>
    eng.calculate(P, dt)                                # FGElectric::Calculate (it runs Thruster->Calculate)

The motor burns no fuel (CalcFuelNeed returns 0) and has no running state: HP = PowerWatts x ThrottlePos / 745.7.
Properties written (engine 0 without [0]): propulsion/engine/{power-hp, set-running, thrust-lbs, fuel-flow-rate-pps,
fuel-flow-rate-gph, fuel-used-lbs} and the propeller's.
"""
import torch

from gpufdm import jsbmath as JM
from gpufdm.propulsion import _num, _t, eng_prop
from gpufdm.props import indexed
from gpufdm.xmlfn import Function

HPTOFTLBSSEC = 550.0
HPTOWATTS = 745.7


class Electric:
    STATE = ("hp", "running", "starter", "starved", "thrust")
    owns_thruster = True
    counts_fuel_used = False

    def __init__(self, e, i, th, device=None):
        self.i = i
        self.th = th
        self.device = device
        self.power_watts = _num(e, "power", HPTOWATTS, "WATTS")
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
        self.adv_name = indexed("fcs/advance-pos-norm", i)
        self.fth_name = indexed("fcs/feather-pos-norm", i)
        self.p = {k: eng_prop(i, k) for k in ("power-hp", "set-running", "fuel-flow-rate-pps", "fuel-flow-rate-gph",
                                              "fuel-used-lbs", "thrust-lbs")}
        self.fuel_density = 6.02

    def state_refs(self):
        return [(self, a) for a in Electric.STATE]

    def steady_done(self):
        pass

    def reset_to_ic(self, like):
        z = torch.zeros_like(like)
        f = torch.zeros_like(like, dtype=torch.bool)
        self.hp, self.thrust = z.clone(), z.clone()
        self.running, self.starter, self.starved = f.clone(), f.clone(), f.clone()
        self.ff_rate, self.fuel_used = z.clone(), z.clone()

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
        elif name == p["power-hp"]:
            self.hp = torch.where(rows, v, self.hp)
        else:
            return self.th.set_prop(P, name, v, rows) if hasattr(self.th, "set_prop") else False
        return True

    def init_running(self, P, dt_last, th):
        pass                                                    # FGEngine::InitRunning: nothing

    def calc_fuel_need(self, dt):
        self.ff_rate_new = torch.zeros_like(self.hp)
        return torch.zeros_like(self.hp)

    def calculate(self, P, dt, thr_override=None):
        th = self.th
        like = P["aero/qbar-psf"]
        self.run_functions(P, self.pre)
        thr = P[self.thr_name] if thr_override is None else _t(thr_override, like)
        if hasattr(th, "advance"):
            th.advance = P[self.adv_name]
            th.feather = P[self.fth_name] != 0.0
            rpm = th.engine_rpm()
        else:
            rpm = torch.zeros_like(like)
        hp = JM.div(self.power_watts * thr, HPTOWATTS)
        power = hp * HPTOFTLBSSEC
        power = torch.where(rpm <= 0.1, torch.clamp(power, min=0.0), power)
        self.hp = hp
        thrust = th.calculate(P, dt, power) if hasattr(th, "advance") else th.calculate(P, power)
        self.thrust = thrust
        self.write(P, None)
        self.run_functions(P, self.post)
        return thrust

    def write(self, P, thrust):
        p = self.p
        P[p["power-hp"]] = self.hp
        P[p["set-running"]] = self.running.to(torch.float64)
        P[p["fuel-flow-rate-pps"]] = self.ff_rate
        P[p["fuel-flow-rate-gph"]] = JM.div(self.ff_rate * 3600, self.fuel_density)
        P[p["fuel-used-lbs"]] = self.fuel_used
        if hasattr(self.th, "write"):
            self.th.write(P)
        else:
            P[p["thrust-lbs"]] = self.thrust
