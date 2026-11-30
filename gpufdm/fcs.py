"""FGFCS (systems, autopilot, flight control), batched (JSBSim 1.3.1 semantics).

One FGFCS object holds every <system>, then <autopilot>, then <flight_control> of the aircraft, in that load order,
and FGFCS::Run executes: the documents' pre-functions, ThrottlePos = ThrottleCmd (and mixture, prop advance,
feather) for every engine, every channel in order, the post-functions. A channel runs every frame, or every n-th
frame (execrate) and only while its execute property is true; its components run in document order and each
writes its own property ("fcs/<name>" unless the name contains '/') and every <output>.

Components (SUPPORTED): pure_gain, scheduled_gain, aerosurface_scale, summer, switch, kinematic, pid, integrator,
fcs_function, lag_filter, lead_lag_filter, washout_filter, second_order_filter, deadband, actuator, sensor (noise from JSBSim's
generator: gpufdm.rng, one noisy sensor per aircraft), angle, distributor, waypoint_heading, waypoint_distance
(gpufdm.geodesic). <delay> where the C++ applies it (switch,
actuator, sensor), clipto (also cyclic).

dt: FGFCSComponent captures fcs->GetChannelDeltaT() in its constructor, i.e. while the model is being loaded, when
FGFDMExec still has its default dT = 1/120 s (the driver calls set_dt(1/60) after load_model): every rate limit,
filter, PID and integrator runs with (1/120) * execrate while the simulation steps 1/60 s. Real behaviour, so it is
reproduced (FCS(..., dt=...) is that load-time step).

State that survives between frames lives in P (component outputs, kinematic positions) or in the component
objects (filter / PID / actuator history, delay lines, channel frame counters), one value per batch element;
FCS.state_refs() lists the latter (CUDA graphs, masked resets).
"""
import math
import re

import torch

from gpufdm import jsbmath as JM
from gpufdm import probe, rng
from gpufdm.props import canon, indexed, mk_property_name
from gpufdm.xmlfn import Function, Table, compile_node

DT = torch.float64
JSBSIM_DEFAULT_DT = 1.0 / 120.0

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


def _surface_writes(name):
    m = _SURF.match(name)
    if m is None:
        return []
    s, unit = m.groups()
    out = [f"fcs/{s}-pos-{'deg' if unit == 'rad' else 'rad'}"]
    return out + ([] if s == "flap" else [f"fcs/mag-{s}-pos-rad"])


# component elements Component handles (tools/coverage.py compares aircraft files against this)
SUPPORTED = {"pure_gain", "scheduled_gain", "aerosurface_scale", "summer", "switch", "kinematic", "pid", "integrator",
             "fcs_function", "lag_filter", "lead_lag_filter", "washout_filter", "second_order_filter", "deadband",
             "actuator", "sensor", "angle", "distributor", "waypoint_heading", "waypoint_distance"}

_OPS = {"==": torch.eq, "eq": torch.eq, "EQ": torch.eq, "!=": torch.ne, "ne": torch.ne, "NE": torch.ne,
        ">": torch.gt, "gt": torch.gt, "GT": torch.gt, ">=": torch.ge, "ge": torch.ge, "GE": torch.ge,
        "<": torch.lt, "lt": torch.lt, "LT": torch.lt, "<=": torch.le, "le": torch.le, "LE": torch.le}


def _prop_name(name):
    name = name or ""                                # FGFCSComponent: Name = "" → "fcs/"
    return canon(name) if "/" in name else "fcs/" + mk_property_name(name, True)


def _param(text):
    """FGParameterValue: a number, or a property (optionally with a leading '-')."""
    t = text.strip()
    try:
        v = float(t)
        return lambda P: v
    except ValueError:
        if t.startswith("-"):
            n = canon(t[1:])
            return lambda P: -P[n]
        n = canon(t)
        return lambda P: P[n]


def _param_el(el, default=0.0):
    return (lambda P: default) if el is None else _param(el.text)


def _input(text):
    """FGPropertyValue: a property, optionally with a leading '-'."""
    t = text.strip()
    if t.startswith("-"):
        n = canon(t[1:])
        return lambda P: -P[n]
    n = canon(t)
    return lambda P: P[n]


def _number(el, tag, default):
    """FindElementValueAsNumber."""
    e = el.find(tag)
    return float(e.text) if e is not None else default


def _condition(test_el):
    """FGCondition: data lines "prop op value" plus nested elements of the same tag → callable(P) -> bool tensor."""
    logic = test_el.get("logic") or "AND"
    assert logic in ("AND", "OR"), logic
    parts = []
    for line in (test_el.text or "").strip().splitlines():
        toks = line.split()
        if not toks:
            continue
        assert len(toks) == 3, line
        lhs, op, rhs = toks
        f_l, f_r, cmp = _input(lhs), _param(rhs), _OPS[op]
        parts.append(lambda P, f_l=f_l, f_r=f_r, cmp=cmp: cmp(torch.as_tensor(f_l(P)), torch.as_tensor(f_r(P))))
    for sub in test_el:
        if isinstance(sub.tag, str) and sub.tag == test_el.tag:
            parts.append(_condition(sub))
    assert parts, "empty conditional"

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


_WP_CACHE = {}          # waypoint geodesics of the current FCS run, cleared by FCS.step


class Component:
    def __init__(self, el, dt):
        self.type = el.tag
        self.dt = dt
        self.name = _prop_name(el.get("name"))
        self.inputs = [_input(i.text) for i in el.findall("input")]
        # OutputNodes: the <output> elements first, then the component's own property (bind() runs last)
        self.outputs = [canon(o.text) for o in el.findall("output")]
        self.inits = [canon(i.text) for i in el.findall("init")]
        assert not self.inits, "<init> not supported"
        clip = el.find("clipto")
        self.clip = None
        self.cyclic = False
        if clip is not None and clip.find("min") is not None and clip.find("max") is not None:
            self.clip = (_param(clip.find("min").text), _param(clip.find("max").text))
            self.cyclic = clip.get("type") == "cyclic"
        self.delay = 0
        d = el.find("delay")
        if d is not None:
            dv = float(d.text)                          # FGParameterValue at load (a property: its load value)
            self.delay = int(dv) if d.get("type") == "frames" else int(dv / dt)
        self.state = []                                 # names of tensor attributes that carry history
        self.counters = []
        t = self.type
        g = el.find("gain")
        if t in ("pure_gain", "scheduled_gain", "aerosurface_scale"):
            self.gain = _param_el(g, 1.0)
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
            self.bias = _number(el, "bias", 0.0)
        elif t == "switch":
            self.tests = []
            for te in el:
                if te.tag == "default":
                    self.tests.append((None, _param(te.get("value"))))
                elif te.tag == "test":
                    self.tests.append((_condition(te), _param(te.get("value"))))
        elif t == "kinematic":
            tr = el.find("traverse")
            self.detents = [float(s.find("position").text) for s in tr.findall("setting")]
            self.times = [float(s.find("time").text) for s in tr.findall("setting")]
            self.scale = el.find("noscale") is None
            self._tabs = {}
        elif t in ("pid", "integrator"):
            if t == "integrator":                   # FGFCS::Load: <c1> renamed <ki>, type trap unless given
                ki = el.find("c1")
                assert ki is not None, "integrator without <c1>"
                ki_type = ki.get("type") or "trap"
            else:
                ki = el.find("ki")
                ki_type = ki.get("type") if ki is not None else None
            self.kp = _param_el(el.find("kp"))
            self.ki = _param_el(ki)
            self.int_type = "none" if ki is None else {"rect": "rect", "trap": "trap", "ab3": "ab3"}.get(ki_type, "ab2")
            self.kd = _param_el(el.find("kd"))
            self.standard = el.get("type") == "standard"
            tr = el.find("trigger")
            self.trigger = canon(tr.text) if tr is not None else None
            pv = el.find("pvdot")
            self.pvdot = _input(pv.text) if pv is not None else None
            self.state = ["in_prev", "in_prev2", "i_total"]
        elif t == "fcs_function":
            fe = el.find("function")
            body = [k for k in fe if k.tag != "description"]
            self.fn = compile_node(body[0])
        elif t in ("lag_filter", "lead_lag_filter", "washout_filter", "second_order_filter"):
            self.c = {i: el.find(f"c{i}") for i in range(1, 7)}
            self.c = {i: _param(e.text) for i, e in self.c.items() if e is not None}
            self.state = ["f_in1", "f_in2", "f_out1", "f_out2", "f_init", "f_input"]
        elif t == "deadband":
            self.width = _param_el(el.find("width"))
            self.db_gain = _number(el, "gain", 1.0)
        elif t == "actuator":
            self.deadband_width = _number(el, "deadband_width", 0.0)
            self.hysteresis_width = _number(el, "hysteresis_width", 0.0)
            self.bias = _number(el, "bias", 0.0)
            self.rate_incr = self.rate_decr = None
            for rl in el.findall("rate_limit"):
                f = _param(rl.text)
                sense = rl.get("sense")
                if sense is None:
                    self.rate_incr = self.rate_decr = f
                elif sense[:4] == "incr":
                    self.rate_incr = f
                elif sense[:4] == "decr":
                    self.rate_decr = f
            lag = el.find("lag")
            self.lag = _param(lag.text) if lag is not None else None
            self.state = ["a_prev_out", "a_hyst", "a_rate", "a_lag_in", "a_lag_out", "a_init", "a_lagval"]
        elif t == "sensor":
            nz = el.find("noise")                   # FGSensor::ProcessSensorSignal: `if (noise_variance != 0.0) Noise()`
            self.noise = 0.0 if nz is None else float(nz.text)
            if self.noise != 0.0:                   # unknown variation -> PERCENT, unknown distribution -> UNIFORM
                self.noise_abs = nz.get("variation") == "ABSOLUTE"
                self.noise_gauss = nz.get("distribution") == "GAUSSIAN"
                self.counters = ["n_idx"]
            q = el.find("quantization")
            self.bits = 0
            if q is not None:
                self.bits = int(_number(q, "bits", 0))
                self.q_min, self.q_max = _number(q, "min", 0.0), _number(q, "max", 0.0)
                self.granularity = (self.q_max - self.q_min) / (1 << self.bits)
            self.bias = _number(el, "bias", 0.0)
            self.s_gain = _number(el, "gain", 0.0)
            self.drift_rate = _number(el, "drift_rate", 0.0)
            self.s_lag = _number(el, "lag", 0.0)
            if self.s_lag != 0.0:
                denom = 2.00 + dt * self.s_lag
                self.s_ca = dt * self.s_lag / denom
                self.s_cb = (2.00 - dt * self.s_lag) / denom
            self.state = ["s_prev_in", "s_prev_out", "s_drift"]
        elif t == "angle":
            ta, sa = el.find("target_angle"), el.find("source_angle")
            self.target = canon(ta.text)
            self.source = canon(sa.text)
            self.t_unit = 0.017453293 if ta.get("unit") == "DEG" else 1.0
            self.s_unit = 0.017453293 if sa.get("unit") == "DEG" else 1.0
            u = el.get("unit")
            assert u in (None, "", "DEG", "RAD"), u
            self.out_unit = 180.0 / math.pi if u == "DEG" else 1.0
        elif t in ("waypoint_heading", "waypoint_distance"):
            # FGWaypoint: four properties (the unit attribute only knows "DEG" = 0.017453293, anything else is radians)
            def ref(tag):
                e = el.find(tag)
                assert e is not None, f"{tag} is required for waypoint component {self.name}"
                return canon(e.text), (0.017453293 if e.get("unit") == "DEG" else 1.0)
            self.wp = [ref(k) for k in ("source_latitude", "source_longitude", "target_latitude", "target_longitude")]
            u = el.get("unit")
            if t == "waypoint_heading":
                assert u in (None, "", "DEG", "RAD"), u
                self.out_unit = _RADTODEG if u == "DEG" else 1.0
            else:
                assert u in (None, "", "FT", "M"), u
                self.out_unit = 0.3048 if u == "M" else 1.0
        elif t == "distributor":
            self.exclusive = el.get("type") == "exclusive"
            assert el.get("type") in ("inclusive", "exclusive"), el.get("type")
            self.cases = []
            for ce in el.findall("case"):
                te = ce.find("test")
                pairs = [(canon(pe.text), _param(pe.get("value"))) for pe in ce.findall("property")]
                self.cases.append((_condition(te) if te is not None else None, pairs))
        else:
            raise NotImplementedError(f"FCS component <{t}> ({self.name})")
        if self.delay:
            self.state = self.state + ["d_buf"]
            self.counters = self.counters + ["d_index"]

    # ---------------------------------------------------------------- state
    def writes(self):
        """Every property Run can write."""
        if self.type == "distributor":
            return sorted({p for _, pairs in self.cases for p, _ in pairs})
        out = []
        for o in self.outputs + [self.name]:
            out += [o] + _surface_writes(o)
        if self.type == "actuator" and self.clip is not None:
            out.append(self.name + "/saturated")
        return out

    def reset_state(self, like):
        """FGFCSComponent::ResetPastStates and the constructor's zeros."""
        z = torch.zeros_like(like)
        t = self.type
        if t in ("pid", "integrator"):
            self.in_prev, self.in_prev2, self.i_total = z.clone(), z.clone(), z.clone()
        elif t.endswith("_filter"):
            self.f_in1, self.f_in2, self.f_out1, self.f_out2 = z.clone(), z.clone(), z.clone(), z.clone()
            self.f_init = torch.ones_like(like, dtype=torch.bool)
            self.f_input = z.clone()
        elif t == "actuator":
            self.a_prev_out, self.a_hyst, self.a_rate, self.a_lag_in, self.a_lag_out = (z.clone() for _ in range(5))
            self.a_init = torch.zeros_like(like, dtype=torch.bool)
            self.a_lagval = z.clone() if self.lag is None else torch.full_like(like, float("nan"))
        elif t == "sensor":
            self.s_prev_in, self.s_prev_out, self.s_drift = z.clone(), z.clone(), z.clone()
            if self.noise != 0.0:
                self.n_idx = torch.zeros_like(like, dtype=torch.long)       # draws taken from JSBSim's generator so far
        if self.delay:
            self.d_buf = torch.zeros(like.shape[0], self.delay, dtype=DT, device=like.device)
            self.d_index = torch.zeros_like(like, dtype=torch.long)

    # ---------------------------------------------------------------- run
    def _clip(self, P, out):
        if self.clip is None:
            return out
        vmin, vmax = _like(self.clip[0](P), out), _like(self.clip[1](P), out)
        rng = vmax - vmin
        if probe.ON:
            probe.hit("fcs.clip_low", out < vmin)
            probe.hit("fcs.clip_high", out > vmax)
        if self.cyclic:
            if probe.ON:
                probe.hit("fcs.clip_cyclic")
            v = out - vmin
            cyc = torch.fmod(v, torch.where(rng != 0.0, rng, torch.ones_like(rng))) + vmin
            cyc = torch.where(cyc < vmin, cyc + rng, cyc)
            new = torch.where(rng != 0.0, cyc, torch.clamp(out, vmin, vmax))
        else:
            new = torch.minimum(torch.maximum(out, vmin), vmax)            # Constrain(min, x, max)
        return torch.where(rng < 0.0, out, new)                            # max < min: clipping is ignored

    def _delay(self, out):
        """FGFCSComponent::Delay: store, advance the index (wrapping at delay), read the oldest."""
        if probe.ON:
            probe.hit("fcs.delay")
        rows = torch.arange(out.shape[0], device=out.device)
        buf = self.d_buf.clone()
        buf[rows, self.d_index] = out
        idx = torch.where(self.d_index == self.delay - 1, torch.zeros_like(self.d_index), self.d_index + 1)
        self.d_buf, self.d_index = buf, idx
        return buf[rows, idx]

    def _set_output(self, P, out):
        for o in self.outputs + [self.name]:
            P[o] = out
            _tie_surface(P, o, out)

    def run(self, P):
        t = self.type
        dt = self.dt
        if probe.ON:
            if probe.ON:
                probe.hit("fcs.type:" + t)
        if t == "pure_gain":
            out = self.gain(P) * self.inputs[0](P)
        elif t == "scheduled_gain":
            x = self.inputs[0](P)
            if getattr(self, "_tdev", None) != x.device:
                self.table.to(x.device)
                self._tdev = x.device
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
            out = 0.0 + self.inputs[0](P)
            for f in self.inputs[1:]:
                out = out + f(P)
            out = out + self.bias
        elif t == "switch":
            like = _like_of(P)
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
            if probe.ON:
                probe.hit("fcs.switch_test_passed", decided)
            if self.delay:
                out = self._delay(out)
        elif t == "kinematic":
            out = self._kinematic(P, dt)
        elif t in ("pid", "integrator"):
            out = self._pid(P, dt)
        elif t == "fcs_function":
            out = _like(self.fn(lambda n: P[n]), _like_of(P))
            if self.inputs:
                out = out * self.inputs[0](P)
        elif t.endswith("_filter"):
            out = self._filter(P, dt)
        elif t == "deadband":
            x = self.inputs[0](P)
            half = 0.5 * _like(self.width(P), x)
            if probe.ON:
                probe.hit("fcs.deadband_inside", x.abs() <= half)
            out = torch.where(x < -half, (x + half) * self.db_gain,
                              torch.where(x > half, (x - half) * self.db_gain, torch.zeros_like(x)))
        elif t == "actuator":
            out = self._actuator(P, dt)
        elif t == "sensor":
            out = self._sensor(P, dt)
            self._set_output(P, out)                # FGSensor clips inside ProcessSensorSignal
            return
        elif t == "angle":
            s = P[self.source] * self.s_unit
            g = P[self.target] * self.t_unit
            x1, y1, x2, y2 = torch.cos(s), torch.sin(s), torch.cos(g), torch.sin(g)
            c = torch.clamp(x1 * x2 + y1 * y2, -1.0, 1.0)      # max(-1, min(c, 1))
            a = torch.acos(c)
            out = torch.where(x1 * y2 >= x2 * y1, a * self.out_unit, -a * self.out_unit)
        elif t in ("waypoint_heading", "waypoint_distance"):
            out = self._waypoint(P)
        elif t == "distributor":
            self._distribute(P)
            return
        out = self._clip(P, out)
        if t == "actuator" and self.clip is not None:
            # FGActuator::Run: saturated = the clipped output sits on a non-zero limit (max tested first)
            vmin, vmax = _like(self.clip[0](P), out), _like(self.clip[1](P), out)
            P[self.name + "/saturated"] = (((out >= vmax) & (vmax != 0.0)) | ((out <= vmin) & (vmin != 0.0))).to(out.dtype)
        self._set_output(P, out)

    def _waypoint(self, P):
        """FGWaypoint::Run: the source is an FGLocation set with SetPositionGeodetic(lon, lat, 0) and read back through
        ComputeDerived (its geodetic latitude and longitude are not exactly the inputs), then FGLocation::GetHeadingTo /
        GetDistanceTo = Geodesic::Inverse to the target. (The C++ throws when a latitude is beyond +-90 degrees; a
        batch cannot, such a row just gives NaN.)"""
        (sl, su), (sn, snu), (tl, tu), (tn, tnu) = self.wp
        src = (P[sl], P[sn], P[tl], P[tn])
        key = tuple(id(x) for x in src) + (su, snu, tu, tnu)
        hit = _WP_CACHE.get(key)                                # a heading and a distance component with the same four
        if hit is None:                                         # inputs (GNCUtilities.xml) share one geodesic per FCS run
            slat, slon = src[0] * su, src[1] * snu
            tlat, tlon = src[2] * tu, src[3] * tnu
            hit = _WP_CACHE[key] = (src,) + self._geodesic(slat, slon, tlat, tlon)
        s12, azi1 = hit[1], hit[2]
        if self.type == "waypoint_heading":
            return azi1 * _DEGTORAD * self.out_unit              # x * 1.0 is exact
        return s12 * self.out_unit

    def _geodesic(self, slat, slon, tlat, tlon):
        from gpufdm import geodesic, inertial
        E = inertial.ELLIPSE
        sinl, cosl = torch.sin(slat), torch.cos(slat)
        RN = JM.rdiv(E.a, torch.sqrt(1.0 - E.e2 * sinl * sinl))
        ecef = [(RN + 0.0) * cosl * torch.cos(slon), (RN + 0.0) * cosl * torch.sin(slon), ((1 - E.e2) * RN + 0.0) * sinl]
        L = JM.location(ecef, E)
        s12, azi1, _ = geodesic.earth().inverse(L["geod_lat"] * _RADTODEG, L["lon"] * _RADTODEG,
                                                tlat * _RADTODEG, tlon * _RADTODEG)
        return s12, azi1

    def _filter(self, P, dt):
        x_new = self.inputs[0](P)
        c = {i: _like(f(P), x_new) for i, f in self.c.items()}
        t = self.type
        if t == "lag_filter":
            denom = 2.0 + dt * c[1]
            ca, cb = dt * c[1] / denom, (2.0 - dt * c[1]) / denom
            y = (x_new + self.f_in1) * ca + self.f_out1 * cb
        elif t == "lead_lag_filter":
            denom = 2.0 * c[3] + dt * c[4]
            ca = (2.0 * c[1] + dt * c[2]) / denom
            cb = (dt * c[2] - 2.0 * c[1]) / denom
            cc = (2.0 * c[3] - dt * c[4]) / denom
            y = x_new * ca + self.f_in1 * cb + self.f_out1 * cc
        elif t == "second_order_filter":
            denom = 4.0 * c[4] + 2.0 * c[5] * dt + c[6] * dt * dt
            ca = (4.0 * c[1] + 2.0 * c[2] * dt + c[3] * dt * dt) / denom
            cb = (2.0 * c[3] * dt * dt - 8.0 * c[1]) / denom
            cc = (4.0 * c[1] - 2.0 * c[2] * dt + c[3] * dt * dt) / denom
            cd = (2.0 * c[6] * dt * dt - 8.0 * c[4]) / denom
            ce = (4.0 * c[4] - 2.0 * c[5] * dt + c[6] * dt * dt) / denom
            y = x_new * ca + self.f_in1 * cb + self.f_in2 * cc - self.f_out1 * cd - self.f_out2 * ce
        else:                                           # washout
            denom = 2.0 + dt * c[1]
            ca, cb = 2.0 / denom, (2.0 - dt * c[1]) / denom
            y = x_new * ca - self.f_in1 * ca + self.f_out1 * cb
        # FGFilter::Run: the first run (Initialize) does not read the input: every history := Output := Input,
        # the member, which is still 0 (constructor / ResetPastStates)
        init = self.f_init
        if probe.ON:
            probe.hit("fcs.filter_first_run", init)
        x = torch.where(init, self.f_input, x_new)
        y = torch.where(init, self.f_input, y)
        self.f_out2 = torch.where(init, y, self.f_out1)
        self.f_in2 = torch.where(init, y, self.f_in1)
        self.f_out1 = y
        self.f_in1 = x
        self.f_input = x
        self.f_init = torch.zeros_like(init)
        return y

    def _actuator(self, P, dt):
        x = self.inputs[0](P)
        out = x
        init = self.a_init
        if self.lag is not None:
            lagv = _like(self.lag(P), x)
            denom = 2.00 + dt * lagv
            ca, cb = dt * lagv / denom, (2.00 - dt * lagv) / denom
            lagged = ca * (out + self.a_lag_in) + self.a_lag_out * cb
            self.a_lag_in = out
            out = torch.where(init, lagged, out)
            self.a_lag_out = out
        if self.rate_incr is not None or self.rate_decr is not None:
            delta = out - self.a_rate
            lim = out
            if self.rate_incr is not None:
                r = _like(self.rate_incr(P), x)
                lim = torch.where(delta > dt * r, self.a_rate + r * dt, lim)
            if self.rate_decr is not None:
                r = -_like(self.rate_decr(P), x)
                lim = torch.where(delta < dt * r, self.a_rate + r * dt, lim)
            if probe.ON:
                probe.hit("fcs.actuator_rate_limited", init & (lim != out))
            out = torch.where(init, lim, out)
            self.a_rate = out
        if self.deadband_width != 0.0:
            h = self.deadband_width / 2.0
            out = torch.where(out < -h, out + h, torch.where(out > h, out - h, torch.zeros_like(out)))
        if self.hysteresis_width != 0.0:
            prev = self.a_hyst
            up = torch.maximum(prev, out - 0.5 * self.hysteresis_width)
            dn = torch.minimum(prev, out + 0.5 * self.hysteresis_width)
            hy = torch.where(out > prev, up, torch.where(out < prev, dn, out))
            if probe.ON:
                probe.hit("fcs.actuator_hysteresis_hold", init & (hy != out))
            out = torch.where(init, hy, out)
            self.a_hyst = out
        if self.bias != 0.0:
            out = out + self.bias
        if self.delay:
            out = self._delay(out)
        self.a_prev_out = out
        self.a_init = torch.ones_like(init)
        return out

    def _sensor(self, P, dt):
        x = self.inputs[0](P)
        out = x
        if self.s_lag != 0.0:
            out = self.s_ca * (out + self.s_prev_in) + self.s_prev_out * self.s_cb
            self.s_prev_out = out
            self.s_prev_in = x
        if self.noise != 0.0:                       # FGSensor::Noise: the next draw of the FDM's generator (gpufdm.rng)
            rv = rng.draw(self.noise_gauss, self.n_idx)
            self.n_idx = self.n_idx + 1
            out = out + self.noise * rv if self.noise_abs else out * (1.0 + self.noise * rv)
        if self.drift_rate != 0.0:
            self.s_drift = self.s_drift + self.drift_rate * dt
            out = out + self.s_drift
        if self.s_gain != 0.0:
            out = out * self.s_gain
        if self.bias != 0.0:
            out = out + self.bias
        if self.delay:
            out = self._delay(out)
        if self.bits != 0:
            if probe.ON:
                probe.hit("fcs.sensor_quantize_clamped", (out < self.q_min) | (out > self.q_max))
            out = torch.clamp(out, min=self.q_min)
            out = torch.where(out > self.q_max, torch.full_like(out, self.q_max), out)
            q = torch.trunc((out - self.q_min) / self.granularity)     # (int)(portion / granularity)
            out = q * self.granularity + self.q_min
        return self._clip(P, out)

    def _distribute(self, P):
        like = _like_of(P)
        done = torch.zeros_like(like, dtype=torch.bool)
        for cond, pairs in self.cases:
            if cond is None:
                apply = torch.ones_like(done)
            else:
                apply = cond(P)
                if self.exclusive:
                    apply = apply & ~done
                done = done | apply
            if probe.ON:
                probe.hit("fcs.distributor_case_applied", apply)
            for p, val in pairs:
                v = _like(val(P), like)
                P[p] = torch.where(apply, v, P[p]) if p in P else torch.where(apply, v, torch.zeros_like(v))

    def _pid(self, P, dt):
        x = self.inputs[0](P)
        dval = self.pvdot(P) if self.pvdot is not None else JM.div(x - self.in_prev, dt)
        test = P[self.trigger] if self.trigger else torch.zeros_like(x)
        integrate = test.abs() < 1e-6
        if self.int_type == "rect":
            d = x
        elif self.int_type == "trap":
            d = 0.5 * (x + self.in_prev)
        elif self.int_type == "ab2":
            d = 1.5 * x - 0.5 * self.in_prev
        elif self.int_type == "ab3":
            d = (23.0 * x - 16.0 * self.in_prev + 5.0 * self.in_prev2) / 12.0
        else:
            d = torch.zeros_like(x)
        d = torch.where(integrate, d, torch.zeros_like(d))
        if probe.ON:
            probe.hit("fcs.pid_integrating", integrate)
            probe.hit("fcs.pid_reset", test < 0.0)
        self.i_total = torch.where(test < 0.0, torch.zeros_like(x), self.i_total)
        self.i_total = self.i_total + self.ki(P) * dt * d
        kp, kd = self.kp(P), self.kd(P)
        if self.standard:
            out = kp * (x + self.i_total + kd * dval)
        else:
            out = kp * x + self.i_total + kd * dval
        self.in_prev2 = torch.where(test < 0.0, torch.zeros_like(x), self.in_prev)
        self.in_prev = x
        return _like(out, x)

    def _kinematic(self, P, dt):
        """FGKinemat::Run. The C++ loops `while (dt0 > 0)`: each pass moves the output across one detent interval or
        uses up the time step; a batch cannot loop on data, so a fixed number of masked passes runs. A pass either
        finishes the row (time step used up, instant interval, output reached the input) or moves the output to the
        end of the interval it is in, so (number of intervals) passes always suffice and any more are no-ops;
        tests/test_kinematic.py compares this against the plain port with 3 + len(detents) passes, bit for bit.
        Everything that depends only on the detents (rates, interval tables) is computed once at load."""
        det = self.detents
        x = self.inputs[0](P)
        if self.scale:
            x = x * det[-1]
        # FGKinemat starts from the value currently in its output property (which another component may have written)
        start_prop = self.outputs[0] if self.outputs else self.name
        out = P[start_prop] if start_prop in P else torch.zeros_like(x)
        x = torch.clamp(x, det[0], det[-1])
        if not dt > 0.0:
            return out.clone()
        if len(det) > 2 and any(det[i] > det[i + 1] for i in range(len(det) - 1)):
            return self._kinematic_ref(P, dt, x, out)           # detents not ascending: no searchsorted
        k = self._kin_consts(x.device)
        if len(det) == 2:
            # one interval [det0, det1] and x already inside it: this_in is x, the rate a constant
            active = ~_equal_to_roundoff(x, out)
            if k["instant"][1]:
                new_out = x
            else:
                this_dt = (x - out).abs() / k["rate1"]
                partial = this_dt > dt
                step = dt * k["rate"][1]
                new_out = torch.where(partial, torch.where(out < x, out + step, out - step), x)
            if probe.ON:
                probe.hit("fcs.kinematic_moving", active)
                probe.hit("fcs.kinematic_partial_step", torch.zeros_like(active) if k["instant"][1] else active & partial)
            return torch.where(active, new_out, out)
        up = out < x                         # the direction never changes inside one call
        dt0 = torch.full_like(x, dt)
        for p in range(len(det) - 1):
            active = ~_equal_to_roundoff(x, out)
            if p:
                active = active & (dt0 > 0.0)
            # ind: first detent index (>= 1) whose interval contains the output, scanning as FGKinemat does:
            # 1 + #{j >= 1 : det[j] <= out} going up, #{det[j] < out} going down (detents ascend)
            ind = 1 + torch.where(x < out, torch.searchsorted(k["tail"], out), torch.searchsorted(k["tail"], out, right=True))
            ind = torch.where(out != out, 1, ind.clamp(1, len(det) - 1))      # a NaN output compares false: ind = 1
            g = k["tab"][ind]                # d_lo, d_hi, rate, instant
            d_lo, d_hi, rate, instant = g[:, 0], g[:, 1], g[:, 2], g[:, 3] != 0.0
            this_in = torch.minimum(torch.maximum(x, d_lo), d_hi)
            this_dt = ((this_in - out) / rate).abs()
            partial = dt0 < this_dt
            stepped = torch.where(up, out + dt0 * rate, out - dt0 * rate)
            new_out = torch.where(instant, x, torch.where(partial, stepped, this_in))
            new_dt0 = torch.where(instant, torch.zeros_like(dt0), dt0 - torch.where(partial, dt0, this_dt))
            if probe.ON:
                probe.hit("fcs.kinematic_moving", active)
                probe.hit("fcs.kinematic_partial_step", active & partial & ~instant)
            out = torch.where(active, new_out, out)
            dt0 = new_dt0
        return out

    def _kinematic_ref(self, P, dt, x, out, passes=None):
        """The plain port of FGKinemat::Run's loop: len(detents) + 1 masked passes, a linear scan for the interval.
        The reference for tests/test_kinematic.py and the fallback for detents that are not ascending."""
        det, tim = self.detents, self.times
        out = out.clone()
        dt0 = torch.full_like(x, dt)
        det_t, tim_t = torch.as_tensor(det, dtype=DT, device=x.device), torch.as_tensor(tim, dtype=DT, device=x.device)
        for _ in range(len(det) + 1 if passes is None else passes):
            active = (dt0 > 0.0) & ~_equal_to_roundoff(x, out)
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

    def _kin_consts(self, dev):
        k = self._tabs.get(dev)
        if k is None:
            det, tim = self.detents, self.times
            rows, instant, rate = [], [], []
            for j in range(len(det)):                        # indexed by ind (0 is never used: same as 1)
                i = max(j, 1)
                inst = tim[i] <= 0.0
                r = (det[i] - det[i - 1]) / (1.0 if inst else tim[i])
                instant.append(inst)
                rate.append(r)
                rows.append([det[i - 1], det[i], r, 1.0 if inst else 0.0])
            k = self._tabs[dev] = {
                "tab": torch.as_tensor(rows, dtype=DT, device=dev),
                "tail": torch.as_tensor(det[1:], dtype=DT, device=dev),
                "rate1": torch.as_tensor([rate[1]], dtype=DT, device=dev),   # tensor divisor: one IEEE division on CUDA
                "rate": rate, "instant": instant}
        return k


def _like_of(P):
    return P["simulation/sim-time-sec"] if "simulation/sim-time-sec" in P else next(iter(P.values()))


class Channel:
    """FGFCSChannel: components, execrate, the optional execute (on/off) property."""

    def __init__(self, el, dt):
        rate = el.get("execrate")
        self.rate = max(1, int(float(rate))) if rate else 1
        ex = el.get("execute")
        self.execute = canon(ex) if ex else None
        self.name = el.get("name")
        self.components = [Component(c, dt * self.rate) for c in el
                           if isinstance(c.tag, str) and c.tag not in ("description", "documentation")]

    def reset(self, like):
        for c in self.components:
            c.reset_state(like)
        self.count = torch.full_like(like, self.rate, dtype=torch.long)    # ExecFrameCountSinceLastRun = ExecRate

    def writes(self):
        return sorted({w for c in self.components for w in c.writes()})

    def state_refs(self):
        refs = [(c, a) for c in self.components for a in c.state + c.counters]
        return refs + ([(self, "count")] if self.rate > 1 else [])

    def run(self, P, sim_dt):
        on = None
        if self.execute is not None:
            on = P[self.execute] != 0.0
        if self.rate > 1:
            cnt = self.count
            if sim_dt != 0.0:                           # FGFCS::GetDt() != 0
                cnt = torch.where(cnt >= self.rate, torch.zeros_like(cnt), cnt) + 1
                self.count = cnt if on is None else torch.where(on, cnt, self.count)
            go = self.count >= self.rate
            on = go if on is None else (on & go)
        if on is None:
            for c in self.components:
                c.run(P)
            return
        if probe.ON:
            probe.hit("fcs.channel_skipped", ~on)
        # masked: run everything, keep the old property values and states where the channel does not execute
        keys = self.writes()
        old_p = {k: P[k] for k in keys if k in P}
        refs = [(c, a) for c in self.components for a in c.state + c.counters]
        old_s = [getattr(c, a) for c, a in refs]
        for c in self.components:
            c.run(P)
        for k in keys:
            if k in P:
                old = old_p.get(k, torch.zeros_like(P[k]))
                P[k] = torch.where(on, P[k], old)
        for (c, a), old in zip(refs, old_s):
            new = getattr(c, a)
            m = on.view(-1, *([1] * (new.dim() - 1)))
            setattr(c, a, torch.where(m, new, old))


class FCS:
    def __init__(self, src, dt=JSBSIM_DEFAULT_DT, n_engines=None):
        """src: a gpufdm.model.Aircraft (every system, autopilot and flight_control), or an <fdm_config> element
        (its flight_control only, as the F-16-only port did). dt = the components' own time step (see above)."""
        if hasattr(src, "systems"):
            docs = src.systems
            n_eng = len(src.engines)
        else:
            docs = [src.find("flight_control")]
            n_eng = 0
        self.n_engines = n_eng if n_engines is None else n_engines
        self.dt = dt
        self.pre, self.post = [], []
        self.channels = []
        for d in docs:
            for f in d.findall("function"):                 # FGModelFunctions::PreLoad / PostLoad
                ftype = f.get("type")
                if ftype in (None, "", "pre"):
                    self.pre.append(Function(f))
                elif ftype == "post":
                    self.post.append(Function(f))
                else:
                    raise NotImplementedError(f"<function type={ftype}> in a system")
            self.channels += [Channel(ch, dt) for ch in d.findall("channel")]
        self.components = [c for ch in self.channels for c in ch.components]
        if sum(getattr(c, "noise", 0.0) != 0.0 for c in self.components) > 1:
            raise NotImplementedError("several noisy sensors share one JSBSim generator: their draws interleave per "
                                      "execution, only one is ported (gpufdm.rng)")

    def reset(self, like):
        for ch in self.channels:
            ch.reset(like)

    def state_refs(self):
        return [r for ch in self.channels for r in ch.state_refs()]

    def set_pid_state(self, name, in_prev, i_total=None):
        for c in self.components:
            if c.name == name:
                c.in_prev = in_prev.clone()
                if i_total is not None:
                    c.i_total = i_total.clone()

    def _functions(self, P, fns):
        for f in fns:
            v = f(lambda n: P[n])
            if f.name:
                P[f.name] = _like(v, _like_of(P))

    def step(self, P, sim_dt=1.0 / 60.0):
        """sim_dt: the simulation step of this run (0 inside RunIC: channels with execrate do not count)."""
        _WP_CACHE.clear()
        self._functions(P, self.pre)
        for i in range(self.n_engines):
            for cmd, pos in (("throttle-cmd-norm", "throttle-pos-norm"), ("mixture-cmd-norm", "mixture-pos-norm"),
                             ("advance-cmd-norm", "advance-pos-norm"), ("feather-cmd-norm", "feather-pos-norm")):
                c = indexed("fcs/" + cmd, i)
                if c in P:
                    P[indexed("fcs/" + pos, i)] = P[c]
        for ch in self.channels:
            ch.run(P, sim_dt)
        self._functions(P, self.post)
        return P
