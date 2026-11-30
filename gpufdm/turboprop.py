"""FGTurboProp (JSBSim 1.3.1), batched: a gas turbine driving a propeller (the engine/thruster pair, like piston.py).

    th = piston.Propeller(thruster_el, propeller_doc, i, device)
    eng = TurboProp(engine_doc, i, th, device)          # <turboprop_engine>
    eng.calculate(P, dt)                                # FGTurboProp::Calculate (it runs Thruster->Calculate)

Calculate: pre-functions, shaft RPM from the propeller (x gear ratio), the propeller's advance / feather / reverse
inputs (reverse: beta range then reverse power), the phase logic (trim, spin-up by the starter, start, off, run), the
IELU torque limiter, then the phase function (Off, Run, SpinUp, Start: N1 and ITT seek their goals exponentially,
power from the EnginePowerRPM_N1 table x EnginePowerVC, fuel flow = PSFC / combustion efficiency x power),
Thruster->Calculate(power) and the post-functions.

Properties written (engine 0 without [0]): propulsion/engine/{n1, reverser, power-hp, itt-c, engtemp-c, ielu_intervent,
combustion_efficiency, EnginePowerVC, set-running, thrust-lbs, fuel-flow-rate-pps, fuel-flow-rate-gph, fuel-used-lbs}
and the propeller's.
Not ported: a rotor or direct thruster behind a turboprop (the aircraft shipped with JSBSim use propellers), the
Condition / GeneratorPower members (nothing in the property tree writes them).
"""
import math

import torch

from gpufdm import jsbmath as JM
from gpufdm import probe
from gpufdm.piston import InternalTable
from gpufdm.propulsion import OFF, RUN, SPINUP, START, TRIM, _num, _t, eng_prop
from gpufdm.props import indexed
from gpufdm.xmlfn import Function, Table

HPTOFTLBSSEC = 550.0


def _expseek(v, target, accel_tau, decel_tau, dt):
    """FGTurboProp::ExpSeek: exponential approach (separate time constants up and down)."""
    ed = math.exp(-dt / decel_tau)
    ea = 1 - math.exp(-dt / accel_tau)
    target = _t(target, v)
    return torch.where(v > target, (v - target) * ed + target,
                       torch.where(v < target, (target - v) * ea + v, v))


def _seek(v, target, accel, decel, dt):
    """FGTurboProp::Seek: linear approach, no overshoot."""
    target = _t(target, v)
    down = v - dt * decel
    down = torch.where(down < target, target, down)
    up = v + dt * accel
    up = torch.where(up > target, target, up)
    return torch.where(v > target, down, torch.where(v < target, up, v))


class TurboProp:
    STATE = ("phase", "n1", "hp", "running", "starter", "starved", "cutoff", "reversed", "ielu", "old_thr", "itt",
             "eng_temp", "oil", "ce", "ff_pph", "ff_rate", "fuel_used", "start_time", "thrust")
    owns_thruster = True

    def __init__(self, e, i, th, device=None):
        self.i = i
        self.th = th
        self.device = device
        assert hasattr(th, "reverse_pitch"), "turboprop needs a propeller thruster"
        num = lambda tag, default: _num(e, tag, default)
        has = lambda t: e.find(t) is not None
        self.idle_n1, self.max_n1 = 30.0, 100.0
        self.beta_end, self.reverse_max = 0.0, 0.0
        self.idle_delay, self.max_starting_time = 1.0, 999999.0
        self.ielu_max_torque, self.itt_delay = -1.0, 0.05
        if has("idlen1"):
            self.idle_n1 = num("idlen1", None)
        if has("maxn1"):
            self.max_n1 = num("maxn1", None)
        if has("betarangeend"):
            self.beta_end = num("betarangeend", None) / 100.0
        self.beta_end = min(max(self.beta_end, 0.0), 0.99999)         # Constrain(0.0, x, 0.99999)
        if has("reversemaxpower"):
            self.reverse_max = num("reversemaxpower", None) / 100.0
        assert has("maxpower") and has("psfc") and has("startern1"), "turboprop engine needs maxpower, psfc, startern1"
        self.max_power = num("maxpower", None)
        self.psfc = num("psfc", None)
        if has("n1idle_max_delay"):
            self.idle_delay = num("n1idle_max_delay", None)
        if has("maxstartingtime"):
            self.max_starting_time = num("maxstartingtime", None)
        self.starter_n1 = num("startern1", None)
        if has("ielumaxtorque"):
            self.ielu_max_torque = num("ielumaxtorque", None)
        if has("itt_delay"):
            self.itt_delay = num("itt_delay", None)
        self.n1_factor = self.max_n1 - self.idle_n1
        # engine functions (FGModelFunctions::Load); a <function name="EnginePowerVC"> is renamed per engine
        self.pre, self.post = [], []
        self.vc_fn = None
        for f in e.findall("function"):
            if f.get("name") == "EnginePowerVC":
                f.set("name", "propulsion/engine[#]/EnginePowerVC")
            ftype = f.get("type")
            fobj = Function(f, device, prefix=i)
            if f.get("name") == "propulsion/engine[#]/EnginePowerVC" and ftype in (None, "", "pre"):
                self.vc_fn = fobj
            if ftype in (None, "", "pre"):
                self.pre.append(fobj)
            elif ftype == "post":
                self.post.append(fobj)
            else:
                raise NotImplementedError(f"engine function type {ftype}")
        tabs = {}
        for t in e.findall("table"):
            name = t.get("name")
            if name == "EnginePowerVC":
                if self.vc_fn is None:                       # the deprecated form: a bare table (an independentVar table)
                    t.set("name", "propulsion/engine[#]/EnginePowerVC")
                    self.vc_tab = Table(t, device, prefix=i)
                    t.set("name", name)
                    continue
            elif name in ("EnginePowerRPM_N1", "ITT_N1", "CombustionEfficiency_N1"):
                tabs[name] = InternalTable(t, device)
            else:
                raise AssertionError(f"unknown turboprop table {name}")
        if self.vc_fn is not None:
            self.vc_tab = None
        assert self.vc_fn is not None or getattr(self, "vc_tab", None) is not None, "turboprop without EnginePowerVC"
        assert "EnginePowerRPM_N1" in tabs and "ITT_N1" in tabs, "turboprop needs EnginePowerRPM_N1 and ITT_N1"
        self.t_power, self.t_itt = tabs["EnginePowerRPM_N1"], tabs["ITT_N1"]
        self.t_ce = tabs.get("CombustionEfficiency_N1") or InternalTable(pairs=[
            (60.0, 12.0 / 52.0), (82.0, 12.0 / 30.0), (96.0, 12.0 / 16.0), (100.0, 1.0), (104.0, 1.5), (110.0, 6.0)],
            device=device)
        self.thr_name = indexed("fcs/throttle-pos-norm", i)
        self.adv_name = indexed("fcs/advance-pos-norm", i)
        self.fth_name = indexed("fcs/feather-pos-norm", i)
        self.vc_name = eng_prop(i, "EnginePowerVC")
        self.p = {k: eng_prop(i, k) for k in ("n1", "reverser", "power-hp", "itt-c", "engtemp-c", "ielu_intervent",
                                              "combustion_efficiency", "set-running", "fuel-flow-rate-pps",
                                              "fuel-flow-rate-gph", "fuel-used-lbs")}
        self.fuel_density = 6.02

    # -------------------------------------------------------------- state
    def state_refs(self):
        return [(self, a) for a in TurboProp.STATE]

    def steady_done(self):
        pass

    def reset_to_ic(self, like):
        """FGEngine::ResetToIC on a freshly loaded engine (SetDefaults: N1 = 0, phase off, Cutoff on, CE = 1; the
        members the C++ leaves uninitialised read as 0)."""
        z = torch.zeros_like(like)
        f = torch.zeros_like(like, dtype=torch.bool)
        self.phase = torch.full_like(like, OFF, dtype=torch.long)
        self.n1, self.hp, self.itt, self.eng_temp, self.oil = z.clone(), z.clone(), z.clone(), z.clone(), z.clone()
        self.running, self.starter, self.starved, self.reversed, self.ielu = (f.clone() for _ in range(5))
        self.cutoff = torch.ones_like(f)
        self.old_thr = z.clone()
        self.ce = torch.ones_like(like)
        self.ff_pph, self.ff_rate, self.fuel_used, self.start_time, self.thrust = (z.clone() for _ in range(5))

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
        elif name == p["n1"]:
            self.n1 = torch.where(rows, v, self.n1)
        elif name == p["reverser"]:
            self.reversed = torch.where(rows, v != 0.0, self.reversed)
        elif name == p["power-hp"]:
            self.hp = torch.where(rows, v, self.hp)
        elif name == p["itt-c"]:
            self.itt = torch.where(rows, v, self.itt)
        elif name == p["engtemp-c"]:
            self.eng_temp = torch.where(rows, v, self.eng_temp)
        elif name == p["ielu_intervent"]:
            self.ielu = torch.where(rows, v != 0.0, self.ielu)
        elif name == p["combustion_efficiency"]:
            self.ce = torch.where(rows, v, self.ce)
        else:
            return self.th.set_prop(P, name, v, rows)
        return True

    def init_running(self, P, dt_last, th):
        """FGTurboProp::InitRunning: Cutoff off, Running on, one Calculate with TotalDeltaT = 0 (phase tpTrim), then
        GetSteadyState (Propulsion.init_running) time-marches it."""
        self.cutoff = torch.zeros_like(self.cutoff)
        self.running = torch.ones_like(self.running)
        P[self.p["set-running"]] = self.running.to(torch.float64)         # calculate() re-reads the tied property
        self.calculate(P, 0.0, thr_override=1.0)

    def calc_fuel_need(self, dt):
        """FGTurboProp::CalcFuelNeed (ConsumeFuel calls it when not starved)."""
        self.ff_rate_new = JM.div(self.ff_pph, 3600.0)
        return self.ff_rate_new * dt

    # -------------------------------------------------------------- FGTurboProp::Calculate
    def calculate(self, P, dt, thr_override=None):
        th = self.th
        like = P["aero/qbar-psf"]
        zero = torch.zeros_like(like)
        get = lambda n: P[n]
        for key, attr in (("set-running", "running"), ("reverser", "reversed")):    # tied, possibly FCS-written
            if self.p[key] in P:
                setattr(self, attr, P[self.p[key]] != 0.0)
        self.run_functions(P, self.pre)
        thr = P[self.thr_name] if thr_override is None else _t(thr_override, like)
        rpm = th.engine_rpm()
        tat = P["propulsion/tat-c"]
        qbar = P["aero/qbar-psf"]

        # ---- the propeller's inputs
        th.advance = P[self.adv_name]
        th.feather = P[self.fth_name] != 0.0
        th.reversed = self.reversed
        th.reverse_coef = torch.where(self.reversed, thr, zero)
        beta = self.reversed & (thr < self.beta_end)
        if probe.ON:
            probe.hit("turboprop.beta_range", beta)
            probe.hit("turboprop.reverse_power", self.reversed & ~(thr < self.beta_end))
        thr = torch.where(self.reversed, torch.where(thr < self.beta_end, zero,
                                                     JM.div(thr - self.beta_end, 1 - self.beta_end) * self.reverse_max),
                          thr)

        # ---- phase logic
        phase = self.phase
        running, starter, cutoff, start_time = self.running, self.starter, self.cutoff, self.start_time
        n1, oil, itt, et = self.n1, self.oil, self.itt, self.eng_temp
        if dt > 0:
            trim = phase == TRIM
            go = trim & running & ~self.starved
            stop = trim & ~go
            if probe.ON:
                probe.hit("turboprop.trim_run", go)
                probe.hit("turboprop.trim_off", stop)
            phase = torch.where(go, RUN, torch.where(stop, OFF, phase))
            n1 = torch.where(go, self.idle_n1, n1)
            oil = torch.where(go, 366.0, torch.where(stop, tat + 273.15, oil))
            cutoff = torch.where(go, False, torch.where(stop, True, cutoff))
            itt = torch.where(stop, tat, itt)
            et = torch.where(stop, tat, et)
        spin = ~running & starter & (phase == OFF)
        if probe.ON:
            probe.hit("turboprop.spinup_begin", spin)
        phase = torch.where(spin, SPINUP, phase)
        start_time = torch.where(spin & (start_time < 0), 0.0, start_time)
        st_start = ~running & ~cutoff & (n1 > 15.0)
        if probe.ON:
            probe.hit("turboprop.start_phase", st_start)
        phase = torch.where(st_start, START, phase)
        start_time = torch.where(st_start, -1.0, start_time)
        phase = torch.where(cutoff & (phase != SPINUP), OFF, phase)
        if dt == 0:
            phase = torch.full_like(phase, TRIM)
        phase = torch.where(self.starved, OFF, phase)

        # ---- IELU limiter
        ielu, old = self.ielu, self.old_thr
        if self.ielu_max_torque > 0.0:
            over = torch.abs(th.tq) > self.ielu_max_torque
            up_ok = thr >= old
            c1 = over & up_ok
            c2 = ~c1 & ielu & up_ok
            if probe.ON:
                probe.hit("turboprop.ielu_down", c1)
                probe.hit("turboprop.ielu_up", c2)
            thr = torch.where(c1, old - 0.1 * dt, torch.where(c2, old + 0.05 * dt, thr))
            ielu = c1 | c2
            old = thr

        # ---- the phase functions, each from the same entry state; the row's phase picks the result
        d = self.idle_delay
        if self.vc_fn is not None:
            vc = _t(self.vc_fn(get), like)
        else:
            vc = _t(self.vc_tab(get), like)
        hold = phase                       # entry phase for the selection below
        m_off, m_run, m_spin, m_start = hold == OFF, hold == RUN, hold == SPINUP, hold == START

        def power_at(n):
            p_hp = self.t_power.get(rpm, n) * vc
            return torch.where(p_hp > self.max_power, self.max_power, p_hp)

        def itt_off(n, e_t):
            return self.t_itt.get(n, torch.full_like(n, 0.1)) + torch.where(
                n > 20.0, zero, JM.div(20 - n, 20.0) * e_t)

        # Off
        ff_o = _seek(self.ff_pph, 0.0, 800.0, 800.0, dt)
        n1_o = _expseek(n1, JM.div(qbar, 15.0), d * 2.5, d * 5, dt)
        oil_o = _expseek(oil, 273.15 + tat, 400.0, 400.0, dt)
        et_o = _expseek(et, tat, 300.0, 400.0, dt)
        itt_o = _expseek(itt, itt_off(n1_o, et_o), self.itt_delay, self.itt_delay * 1.2, dt)
        hp_o = torch.where(rpm > 5.0, zero - 0.012, zero)
        # Run
        n1_r = _expseek(n1, self.idle_n1 + thr * self.n1_factor, d, d * 2.4, dt)
        hp_r = power_at(n1_r)
        ce_r = self.t_ce.get(n1_r)
        ff_r = JM.rdiv(self.psfc, ce_r) * hp_r
        et_r = _expseek(et, itt, 300.0, 400.0, dt)
        itt_r = _expseek(itt, self.t_itt.get((n1_r - n1) * 300 + n1_r, torch.ones_like(n1)), self.itt_delay,
                         self.itt_delay * 1.2, dt)
        oil_r = _seek(oil, 353.15, 0.4 - n1_r * 0.001, 0.04, dt)
        # SpinUp
        n1_s = _expseek(n1, self.starter_n1, d * 6, d * 2.4, dt)
        et_s = _expseek(et, tat, 300.0, 400.0, dt)
        itt_s = _expseek(itt, itt_off(n1_s, et_s), self.itt_delay, self.itt_delay * 1.2, dt)
        oil_s = _expseek(oil, 273.15 + tat, 400.0, 400.0, dt)
        hp_s = power_at(n1_s)
        st_s = torch.where(start_time >= 0, start_time + dt, start_time)
        timeout = (st_s > self.max_starting_time) & (self.max_starting_time > 0)
        if probe.ON:
            probe.hit("turboprop.spinup_timeout", m_spin & timeout)
        # Start
        ok = (n1 > 15.0) & ~self.starved
        low = ok & (n1 < self.idle_n1)
        done = ok & ~(n1 < self.idle_n1)
        if probe.ON:
            probe.hit("turboprop.start_low", m_start & low)
            probe.hit("turboprop.start_done", m_start & done)
            probe.hit("turboprop.start_fail", m_start & ~ok)
        n1_t = _expseek(n1, self.idle_n1 * 1.1, d * 4, d * 2.4, dt)
        hp_t = power_at(n1)                                          # the table sees the N1 before the seek
        ce_t = self.t_ce.get(n1_t)
        ff_t = JM.rdiv(self.psfc, ce_t) * hp_t
        et_t = _expseek(et, itt, 300.0, 400.0, dt)
        itt_t = _expseek(itt, self.t_itt.get((n1_t - n1) * 300 + n1_t, torch.ones_like(n1)), self.itt_delay,
                         self.itt_delay * 1.2, dt)
        oil_t = _seek(oil, 353.15, 0.4 - n1_t * 0.001, 0.04, dt)

        W = torch.where
        lowm = m_start & low
        new_n1 = W(m_off, n1_o, W(m_run, n1_r, W(m_spin, n1_s, W(lowm, n1_t, n1))))
        new_oil = W(m_off, oil_o, W(m_run, oil_r, W(m_spin, oil_s, W(lowm, oil_t, oil))))
        new_et = W(m_off, et_o, W(m_run, et_r, W(m_spin, et_s, W(lowm, et_t, et))))
        new_itt = W(m_off, itt_o, W(m_run, itt_r, W(m_spin, itt_s, W(lowm, itt_t, itt))))
        new_ff = W(m_off, ff_o, W(m_run, ff_r, W(m_spin, zero, W(lowm, ff_t, W(m_start & done, zero, self.ff_pph)))))
        new_ce = W(m_run, ce_r, W(lowm, ce_t, self.ce))
        hp = W(m_off, hp_o, W(m_run, hp_r, W(m_spin, hp_s, W(lowm, hp_t, zero))))
        new_running = W(m_off | m_spin, False, W(m_run | (m_start & done), True, running))
        new_starter = W(m_run | (m_start & done) | (m_start & ~ok), False, starter)
        new_phase = W(m_spin & timeout, OFF, W(m_start & done, RUN, W(m_start & ~ok, OFF, hold)))
        new_st = W(m_spin, W(timeout, -1.0, st_s), start_time)

        # ---- the propeller
        p_ftlb = hp * HPTOFTLBSSEC
        p_ftlb = W(rpm <= 0.1, torch.clamp(p_ftlb, min=0.0), p_ftlb)
        self.phase, self.n1, self.hp, self.running, self.starter = new_phase, new_n1, hp, new_running, new_starter
        self.cutoff, self.itt, self.eng_temp, self.oil, self.ce = cutoff, new_itt, new_et, new_oil, new_ce
        self.ff_pph, self.start_time, self.ielu, self.old_thr = new_ff, new_st, ielu, old
        thrust = th.calculate(P, dt, p_ftlb)
        self.write(P, None)
        P[self.vc_name] = vc
        self.run_functions(P, self.post)
        return thrust

    def write(self, P, thrust):
        p = self.p
        P[p["n1"]] = self.n1
        P[p["reverser"]] = self.reversed.to(torch.float64)
        P[p["power-hp"]] = self.hp
        P[p["itt-c"]] = self.itt
        P[p["engtemp-c"]] = self.eng_temp
        P[p["ielu_intervent"]] = self.ielu.to(torch.float64)
        P[p["combustion_efficiency"]] = self.ce
        P[p["set-running"]] = self.running.to(torch.float64)
        P[p["fuel-flow-rate-pps"]] = self.ff_rate
        P[p["fuel-flow-rate-gph"]] = JM.div(self.ff_rate * 3600, self.fuel_density)
        P[p["fuel-used-lbs"]] = self.fuel_used
        self.th.write(P)

