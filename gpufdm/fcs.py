"""FGFCS for the component types f16.xml uses, batched (JSBSim 1.3.1 semantics).

Supported: pure_gain, scheduled_gain, aerosurface_scale, summer, switch, kinematic, pid, fcs_function.
Components run in document order, channel by channel, every frame; each writes its own property
("fcs/<name>" unless the name already contains '/') and any <output> properties.

State that survives between frames lives in P (component outputs, kinematic positions) or in this object
(PID: previous inputs and the integrator), one value per batch element.
"""
import math
import re

import torch

from gpufdm import jsbmath as JM
from gpufdm.xmlfn import Function, Table, compile_node

DT = torch.float64

# FGFCS ties the surface positions as linked properties (FGFCS.cpp:732-764, Set*Pos): writing -pos-rad also sets
# -pos-deg (× radtodeg) and vice versa, and both set mag-…-pos-rad = |rad| (no mag for the flaps). -pos-norm is separate.
_SURF = re.compile(r"^fcs/(left-aileron|right-aileron|elevator|rudder|flap|speedbrake|spoiler)-pos-(rad|deg)$")
_DEGTORAD = math.pi / 180.0
_RADTODEG = 180.0 / math.pi


def _tie_surface(P, name, v):
    m = _SURF.match(name)
    if m is None:
        return
    s, unit = m.groups()
    if unit == "rad":
        rad = v
        P[f"fcs/{s}-pos-deg"] = v * _RADTODEG
    else:
        rad = v * _DEGTORAD
        P[f"fcs/{s}-pos-rad"] = rad
    if s != "flap":
        P[f"fcs/mag-{s}-pos-rad"] = torch.abs(rad)
# component elements Component handles (tools/coverage.py compares aircraft files against this)
SUPPORTED = {"pure_gain", "scheduled_gain", "aerosurface_scale", "summer", "switch", "kinematic", "pid", "fcs_function"}

_OPS = {"==": torch.eq, "eq": torch.eq, "EQ": torch.eq, "!=": torch.ne, "ne": torch.ne, "NE": torch.ne,
        ">": torch.gt, "gt": torch.gt, "GT": torch.gt, ">=": torch.ge, "ge": torch.ge, "GE": torch.ge,
        "<": torch.lt, "lt": torch.lt, "LT": torch.lt, "<=": torch.le, "le": torch.le, "LE": torch.le}


def _prop_name(name):
    return name if "/" in name else "fcs/" + name


def _num_or_prop(text):
    t = text.strip()
    try:
        v = float(t)
        return lambda P: v
    except ValueError:
        sign = -1.0 if t.startswith("-") else 1.0
        n = t.lstrip("-")
        return lambda P: sign * P[n]


def _input(text):
    t = text.strip()
    if t.startswith("-"):
        n = t[1:]
        return lambda P: -P[n]
    return lambda P: P[t]


def _condition(test_el):
    """<test logic="AND|OR"> lines "prop op value" (and nested <test>) → callable(P) -> bool tensor."""
    logic = (test_el.get("logic") or "AND").upper()
    parts = []
    for line in (test_el.text or "").strip().splitlines():
        toks = line.split()
        if not toks:
            continue
        assert len(toks) == 3, line
        lhs, op, rhs = toks
        f_l, f_r, cmp = _num_or_prop(lhs), _num_or_prop(rhs), _OPS[op]
        parts.append(lambda P, f_l=f_l, f_r=f_r, cmp=cmp: cmp(torch.as_tensor(f_l(P)), torch.as_tensor(f_r(P))))
    for sub in test_el.findall("test"):
        parts.append(_condition(sub))

    def ev(P):
        out = parts[0](P)
        for p in parts[1:]:
            out = (out & p(P)) if logic == "AND" else (out | p(P))
        return out
    return ev


def _like(v, like):
    """A value (float or tensor) as a tensor on like's device, broadcast to like's shape."""
    if torch.is_tensor(v):
        return v.to(dtype=DT).expand_as(like)
    return torch.full_like(like, float(v))           # no host→device copy (CUDA-graph safe)


def _equal_to_roundoff(a, b):
    eps = 2.0 * 2.220446049250313e-16
    return (a - b).abs() <= eps * torch.maximum(a.abs(), b.abs())


class Component:
    def __init__(self, el):
        self.type = el.tag
        self.name = _prop_name(el.get("name"))
        self.inputs = [_input(i.text) for i in el.findall("input")]
        self.outputs = [o.text.strip() for o in el.findall("output")]
        clip = el.find("clipto")
        self.clip = None
        if clip is not None:
            self.clip = (_num_or_prop(clip.find("min").text), _num_or_prop(clip.find("max").text))
            assert clip.get("type") != "cyclic", "cyclic clip not supported"
        g = el.find("gain")
        self.gain = _num_or_prop(g.text) if g is not None else (lambda P: 1.0)
        t = self.type
        if t == "pure_gain":
            pass
        elif t == "scheduled_gain":
            self.table = Table(el.find("table"))
        elif t == "aerosurface_scale":
            d, r = el.find("domain"), el.find("range")
            self.in_min, self.in_max = (-1.0, 1.0) if d is None else (float(d.find("min").text), float(d.find("max").text))
            self.out_min, self.out_max = (0.0, 0.0) if r is None else (float(r.find("min").text), float(r.find("max").text))
            zc = el.find("zero_centered")
            self.zero_centered = not (zc is not None and zc.text.strip() in ("0", "false"))
        elif t == "summer":
            b = el.find("bias")
            self.bias = float(b.text) if b is not None else 0.0
        elif t == "switch":
            self.tests = []
            for te in el:
                if te.tag == "default":
                    self.tests.append((None, _num_or_prop(te.get("value"))))
                elif te.tag == "test":
                    self.tests.append((_condition(te), _num_or_prop(te.get("value"))))
            assert el.find("delay") is None, "switch delay not supported"
        elif t == "kinematic":
            tr = el.find("traverse")
            self.detents = [float(s.find("position").text) for s in tr.findall("setting")]
            self.times = [float(s.find("time").text) for s in tr.findall("setting")]
            self.scale = el.find("noscale") is None
            self._tabs = {}
        elif t == "pid":
            self.kp = _num_or_prop(el.find("kp").text) if el.find("kp") is not None else (lambda P: 0.0)
            ki = el.find("ki")
            self.ki = _num_or_prop(ki.text) if ki is not None else (lambda P: 0.0)
            self.int_type = "none" if ki is None else {"rect": "rect", "trap": "trap", "ab3": "ab3"}.get(ki.get("type"), "ab2")
            self.kd = _num_or_prop(el.find("kd").text) if el.find("kd") is not None else (lambda P: 0.0)
            self.standard = el.get("type") == "standard"
            tr = el.find("trigger")
            self.trigger = tr.text.strip() if tr is not None else None
            assert el.find("pvdot") is None, "pvdot not supported"
        elif t == "fcs_function":
            fe = el.find("function")
            body = [k for k in fe if k.tag != "description"]
            self.fn = compile_node(body[0])
        else:
            raise NotImplementedError(f"FCS component <{t}> ({self.name})")

    def reset_state(self, like):
        z = torch.zeros_like(like)
        self.in_prev, self.in_prev2, self.i_total = z.clone(), z.clone(), z.clone()

    def run(self, P, dt):
        t = self.type
        if t == "pure_gain":
            out = self.gain(P) * self.inputs[0](P)
        elif t == "scheduled_gain":
            x = self.inputs[0](P)
            if self.table.x.device != x.device:
                self.table.to(x.device)
            out = self.gain(P) * self.table(lambda n: P[n]) * x
        elif t == "aerosurface_scale":
            x = self.inputs[0](P)
            if self.zero_centered:
                out = torch.where(x == 0.0, torch.zeros_like(x),
                                  torch.where(x > 0, JM.div(x, self.in_max) * self.out_max, JM.div(x, self.in_min) * self.out_min))
            else:
                out = self.out_min + ((x - self.in_min) / (self.in_max - self.in_min)) * (self.out_max - self.out_min)
            out = out * self.gain(P)
        elif t == "summer":
            out = self.inputs[0](P)
            for f in self.inputs[1:]:
                out = out + f(P)
            out = out + self.bias
        elif t == "switch":
            like = P["simulation/sim-time-sec"] if "simulation/sim-time-sec" in P else next(iter(P.values()))
            out = torch.zeros_like(like)
            decided = torch.zeros_like(like, dtype=torch.bool)
            default = torch.zeros_like(like)
            for cond, val in self.tests:            # same scan as FGSwitch::Run: first passing test wins
                if cond is None:
                    default = _like(val(P), like)
                    continue
                c = cond(P) & ~decided
                out = torch.where(c, _like(val(P), like), out)
                decided = decided | c
            out = torch.where(decided, out, default)
        elif t == "kinematic":
            out = self._kinematic(P, dt)
        elif t == "pid":
            out = self._pid(P, dt)
        elif t == "fcs_function":
            out = self.fn(lambda n: P[n])
        if self.clip is not None:
            out = torch.clamp(out, _like(self.clip[0](P), out), _like(self.clip[1](P), out))
        for o in [self.name] + self.outputs:
            P[o] = out
            _tie_surface(P, o, out)

    def _pid(self, P, dt):
        x = self.inputs[0](P)
        dval = JM.div(x - self.in_prev, dt)
        test = P[self.trigger] if self.trigger else torch.zeros_like(x)
        integrate = test.abs() < 1e-6
        if self.int_type == "rect":
            d = x
        elif self.int_type == "trap":
            d = 0.5 * (x + self.in_prev)
        elif self.int_type == "ab2":
            d = 1.5 * x - 0.5 * self.in_prev
        elif self.int_type == "ab3":
            raise NotImplementedError("ab3 needs a third history value")
        else:
            d = torch.zeros_like(x)
        d = torch.where(integrate, d, torch.zeros_like(d))
        self.i_total = torch.where(test < 0.0, torch.zeros_like(x), self.i_total)
        self.i_total = self.i_total + self.ki(P) * dt * d
        kp, kd = self.kp(P), self.kd(P)
        if self.standard:
            out = kp * (x + self.i_total + kd * dval)
        else:
            out = kp * x + self.i_total + kd * dval
        self.in_prev2 = torch.where(test < 0.0, torch.zeros_like(x), self.in_prev)
        self.in_prev = x
        return out

    def _kinematic(self, P, dt):
        det, tim = self.detents, self.times
        x = self.inputs[0](P)
        if self.scale:
            x = x * det[-1]
        # FGKinemat starts from the value currently in its output property (which another component may have written)
        start_prop = self.outputs[0] if self.outputs else self.name
        out = P[start_prop].clone() if start_prop in P else torch.zeros_like(x)
        x = torch.clamp(x, det[0], det[-1])
        dt0 = torch.full_like(x, dt)
        dev_tabs = self._tabs.get(x.device)
        if dev_tabs is None:
            dev_tabs = self._tabs[x.device] = (torch.as_tensor(det, dtype=DT, device=x.device),
                                               torch.as_tensor(tim, dtype=DT, device=x.device))
        det_t, tim_t = dev_tabs
        # a fixed number of masked passes (no data-dependent early exit → no host sync, CUDA-graph safe);
        # each pass finishes one detent interval or the time step, so len(det) + 1 passes always suffice
        for _ in range(len(det) + 1):
            active = (dt0 > 0.0) & ~_equal_to_roundoff(x, out)
            # ind: first detent index (>= 1) whose interval contains the output, scanning as FGKinemat does
            # (detents ascend, so the scan condition is monotone in j: ind = 1 + #{j >= 1 : cond(j)})
            going_down = x < out
            ind = torch.ones_like(x, dtype=torch.long)
            for j in range(1, len(det)):
                cond = torch.where(going_down, det[j] < out, det[j] <= out)
                ind = ind + cond.to(torch.long)
            ind = ind.clamp(1, len(det) - 1)
            d_hi = det_t[ind]
            d_lo = det_t[ind - 1]
            t_seg = tim_t[ind]
            instant = t_seg <= 0.0
            rate = (d_hi - d_lo) / torch.where(instant, torch.ones_like(t_seg), t_seg)
            this_in = torch.minimum(torch.maximum(x, d_lo), d_hi)
            this_dt = ((this_in - out) / rate).abs()
            partial = dt0 < this_dt
            stepped = torch.where(out < x, out + dt0 * rate, out - dt0 * rate)
            new_out = torch.where(instant, x, torch.where(partial, stepped, this_in))
            new_dt0 = torch.where(instant, torch.zeros_like(dt0), dt0 - torch.where(partial, dt0, this_dt))
            out = torch.where(active, new_out, out)
            dt0 = torch.where(active, new_dt0, dt0)
        return out


# FGFCSComponent captures dt in its constructor (fcs->GetChannelDeltaT()), i.e. while the model is being loaded,
# when FGFDMExec still has its default dT = 1/120 s. The driver calls set_dt(1/60) only
# after load_model, so every rate limit, PID derivative and integrator in the FCS runs with dt = 1/120 while the
# simulation steps 1/60 s: the surfaces move at half their nominal rate. Real behaviour, so we reproduce it.
JSBSIM_DEFAULT_DT = 1.0 / 120.0


class FCS:
    def __init__(self, root, dt=JSBSIM_DEFAULT_DT):
        """dt = the FCS components' own time step (see JSBSIM_DEFAULT_DT), not the simulation step."""
        fc = root.find("flight_control")
        self.components = [Component(c) for ch in fc.findall("channel") for c in ch
                           if c.tag not in ("description",) and isinstance(c.tag, str)]
        self.dt = dt

    def reset(self, like):
        for c in self.components:
            if c.type == "pid":
                c.reset_state(like)

    def set_pid_state(self, name, in_prev, i_total=None):
        for c in self.components:
            if c.name == name:
                c.in_prev = in_prev.clone()
                if i_total is not None:
                    c.i_total = i_total.clone()

    def step(self, P):
        for c in self.components:
            c.run(P, self.dt)
        return P
