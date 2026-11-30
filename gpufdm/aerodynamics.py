"""FGAerodynamics (JSBSim 1.3.1), batched.

Axis systems as DetermineAxisSystem decides them: forces LIFT/DRAG/SIDE (wind), X/Y/Z (body, or frame="STABILITY" /
"WIND"), AXIAL/NORMAL/SIDE (body axial-normal); moments ROLL/PITCH/YAW in the body (default), stability or wind
frame. A second <axis> of the same name replaces the first (AeroFunctions[idx] = ...). Functions with
apply_at_cg="true" add their force at the CG (no moment). <alphalimits> (stall warning), <hysteresis_limits>
(aero/stall-hyst-norm, a latch that survives between frames), <aero_ref_pt_shift_x>, aero-level pre/post functions.

Run, in the C++ order: aero/cl-squared from the previous frame's lift (when qbar > 1), pre-functions, aero/bi2vel
and aero/ci2vel (kept when vt = 0), alpha-wing, qbar-area, stall warning and hysteresis, the axis sums (each
function's value is written to its property: functions read later in the same frame see it, earlier ones see the
previous frame's, as FGFunction's cache does), native → body forces, moments about the CG = MRC moments (to body)
+ r × F with r = StructuralToBody(AERORP) − shift, at-CG forces added, wind-axis forces and L/D.

Inputs from P: aero/qbar-psf, aero/alpha-rad, velocities/vt-fps, inertia/cg-*, metrics/* (the loaded values), and
whatever the functions reference; _aux/Tw2b and _aux/Tb2w (FGAuxiliary's matrices) when present.
"""
import torch

from gpufdm import jsbmath as JM
from gpufdm import probe
from gpufdm import units as U
from gpufdm.xmlfn import Function

FORCE_AXES = ("DRAG", "SIDE", "LIFT")
MOMENT_AXES = ("ROLL", "PITCH", "YAW")
AXIS_IDX = {"DRAG": 0, "SIDE": 1, "LIFT": 2, "ROLL": 3, "PITCH": 4, "YAW": 5, "AXIAL": 0, "NORMAL": 2,
            "X": 0, "Y": 1, "Z": 2}
IN_TO_FT = 1.0 / 12.0


def metrics_constants(root):
    """metrics/* as FGAircraft::Load converts them (used when P does not carry them)."""
    m = root.find("metrics")
    out = {"metrics/Sw-sqft": U.number(m, "wingarea", "FT2", 0.0), "metrics/bw-ft": U.number(m, "wingspan", "FT", 0.0),
           "metrics/cbarw-ft": U.number(m, "chord", "FT", 0.0), "metrics/iw-rad": U.number(m, "wing_incidence", "RAD", 0.0),
           "metrics/Sh-sqft": U.number(m, "htailarea", "FT2", 0.0), "metrics/lh-ft": U.number(m, "htailarm", "FT", 0.0),
           "metrics/Sv-sqft": U.number(m, "vtailarea", "FT2", 0.0), "metrics/lv-ft": U.number(m, "vtailarm", "FT", 0.0)}
    for e in m.findall("location"):
        if e.get("name") == "AERORP":
            for a, v in zip("xyz", U.triplet(e, "IN")):
                out[f"metrics/aero-rp-{a}-in"] = v
    return out


def _axis_types(aero):
    force, moment = None, None
    for ax in aero.findall("axis"):
        name, frame = ax.get("name"), ax.get("frame") or ""
        kind = {"BODY": "body", "": "body", "STABILITY": "stability", "WIND": "wind"}.get(frame)
        if name in ("X", "Y", "Z"):
            assert kind is not None, frame
            force = force or kind
        elif name in MOMENT_AXES:
            assert kind is not None, frame
            moment = moment or kind
        elif name in ("LIFT", "DRAG"):
            force = force or "wind"
        elif name == "SIDE":
            pass
        elif name in ("AXIAL", "NORMAL"):
            force = force or "axial-normal"
        else:
            raise ValueError(f"unknown aerodynamic axis {name}")
    return force or "wind", moment or "body"


class Aerodynamics:
    def __init__(self, root, device=None):
        aero = root.find("aerodynamics")
        self.consts = metrics_constants(root)
        self.pre = [Function(f, device) for f in aero.findall("function") if f.get("type") in (None, "", "pre")]
        self.post = [Function(f, device) for f in aero.findall("function") if f.get("type") == "post"]
        self.force_type, self.moment_type = _axis_types(aero)
        self.axes = {i: ([], []) for i in range(6)}
        for ax in aero.findall("axis"):
            fs, cg = [], []
            for f in ax.findall("function"):
                (cg if f.get("apply_at_cg") == "true" else fs).append(Function(f, device))
            self.axes[AXIS_IDX[ax.get("name")]] = (fs, cg)
        self.alphaclmin = self.alphaclmax = 0.0
        self.alphahystmin = self.alphahystmax = 0.0
        al = aero.find("alphalimits")
        if al is not None:
            u = al.get("unit") or "RAD"
            self.alphaclmin = U.convert(float(al.find("min").text), u, "RAD")
            self.alphaclmax = U.convert(float(al.find("max").text), u, "RAD")
        hl = aero.find("hysteresis_limits")
        if hl is not None:
            u = hl.get("unit") or "RAD"
            self.alphahystmin = U.convert(float(hl.find("min").text), u, "RAD")
            self.alphahystmax = U.convert(float(hl.find("max").text), u, "RAD")
        sh = aero.find("aero_ref_pt_shift_x")
        self.rp_shift = Function(sh.find("function"), device) if sh is not None else None
        # kept for callers of the F-16-only version
        self.rp = [self.consts.get(f"metrics/aero-rp-{a}-in", 0.0) for a in "xyz"]
        self.span = self.consts["metrics/bw-ft"]
        self.chord = self.consts["metrics/cbarw-ft"]

    def _c(self, P, name):
        return P[name] if name in P else self.consts[name]

    def step(self, P):
        cache = {}

        def get(name):
            if name in cache:
                return cache[name]
            if name in P:
                return P[name]
            return torch.as_tensor(self.consts[name], dtype=torch.float64)

        vt = P["velocities/vt-fps"]
        qbar = P["aero/qbar-psf"]
        alpha = P["aero/alpha-rad"]
        z = torch.zeros_like(vt)
        Sw = self._c(P, "metrics/Sw-sqft")
        span, chord = self._c(P, "metrics/bw-ft"), self._c(P, "metrics/cbarw-ft")

        # cl-squared from the previous frame's wind-axis lift
        prev_clsq = P.get("aero/cl-squared", z)
        prev_lift = P.get("forces/fwz-aero-lbs", z)
        safe_q = torch.where(qbar > 1.0, qbar, torch.ones_like(qbar))
        cl = prev_lift / (Sw * safe_q)
        cache["aero/cl-squared"] = torch.where(qbar > 1.0, cl * cl, prev_clsq)
        if probe.ON:
            probe.hit("aero.qbar_le_1", qbar <= 1.0)

        for f in self.pre:
            v = f(get)
            if f.name:
                cache[f.name] = torch.as_tensor(v, dtype=torch.float64).expand_as(vt)
            f.write_tables(cache)

        twovel = 2.0 * vt
        if probe.ON:
            probe.hit("aero.vt_zero", twovel == 0)
        safe = torch.where(twovel != 0, twovel, torch.ones_like(twovel))
        # JSBSim keeps the previous value when vt == 0
        cache["aero/bi2vel"] = torch.where(twovel != 0, JM.rdiv(span, safe) if not torch.is_tensor(span) else span / safe,
                                           P.get("aero/bi2vel", z))
        cache["aero/ci2vel"] = torch.where(twovel != 0, JM.rdiv(chord, safe) if not torch.is_tensor(chord) else chord / safe,
                                           P.get("aero/ci2vel", z))
        cache["aero/alpha-wing-rad"] = alpha + self._c(P, "metrics/iw-rad")
        cache["aero/qbar-area"] = Sw * qbar
        amax = P.get("aero/alpha-max-rad", torch.full_like(vt, self.alphaclmax))
        if self.alphaclmax != 0 or "aero/alpha-max-rad" in P:
            safe_a = torch.where(amax != 0, amax, torch.ones_like(amax))
            stall = torch.where(alpha > 0.85 * amax, 10 * (alpha / safe_a - 0.85), z)
            cache["systems/stall-warn-norm"] = torch.where(amax != 0, stall, P.get("systems/stall-warn-norm", z))
            if probe.ON:
                probe.hit("aero.stall_warning", (amax != 0) & (alpha > 0.85 * amax))
        if self.alphahystmax != 0.0 and self.alphahystmin != 0.0:
            prev = P.get("aero/stall-hyst-norm", z)
            if probe.ON:
                probe.hit("aero.hyst_set", alpha > self.alphahystmax)
                probe.hit("aero.hyst_reset", alpha < self.alphahystmin)
            cache["aero/stall-hyst-norm"] = torch.where(alpha > self.alphahystmax, torch.ones_like(z),
                                                        torch.where(alpha < self.alphahystmin, z, prev))

        def axis_sum(i, at_cg):
            tot = torch.zeros_like(vt)
            for f in self.axes[i][1 if at_cg else 0]:
                v = torch.as_tensor(f(get), dtype=torch.float64).expand_as(vt)
                if f.name:
                    cache[f.name] = v
                f.write_tables(cache)
                tot = tot + v
            return tot

        Fn, Fcg = [], []
        for i in range(3):
            Fn.append(axis_sum(i, False))
            Fcg.append(axis_sum(i, True))

        if "_aux/Tw2b[0,0]" in P:
            Tw2b = [[P[f"_aux/Tw2b[{i},{j}]"] for j in range(3)] for i in range(3)]
        else:
            b = P["aero/beta-rad"]
            ca, sa, cb, sb = torch.cos(alpha), torch.sin(alpha), torch.cos(b), torch.sin(b)
            Tw2b = [[ca * cb, -ca * sb, -sa], [sb, cb, z], [sa * cb, -sa * sb, ca]]
        if "_aux/Tb2w[0,0]" in P:
            Tb2w = [[P[f"_aux/Tb2w[{i},{j}]"] for j in range(3)] for i in range(3)]
        else:
            Tb2w = [[Tw2b[j][i] for j in range(3)] for i in range(3)]
        ca, sa = torch.cos(alpha), torch.sin(alpha)
        o = torch.ones_like(vt)
        Ts2b = [[ca, z, -sa], [z, o, z], [sa, z, ca]]
        Tb2s = [[Ts2b[j][i] for j in range(3)] for i in range(3)]

        def to_body(v, kind):
            if kind == "body":
                return v
            if kind == "wind":
                return JM.mv(Tw2b, [-v[0], v[1], -v[2]])
            if kind == "axial-normal":
                return [-v[0], v[1], -v[2]]
            return JM.mv(Ts2b, [-v[0], v[1], -v[2]])          # stability

        if self.force_type == "body":
            if probe.ON:
                probe.hit("aero.cfg_force_body")
        elif self.force_type == "wind":
            if probe.ON:
                probe.hit("aero.cfg_force_wind")
        elif self.force_type == "axial-normal":
            if probe.ON:
                probe.hit("aero.cfg_force_axial_normal")
        else:
            if probe.ON:
                probe.hit("aero.cfg_force_stability")
        if self.moment_type == "stability":
            if probe.ON:
                probe.hit("aero.cfg_moment_stability")
        elif self.moment_type == "wind":
            if probe.ON:
                probe.hit("aero.cfg_moment_wind")
        if any(self.axes[i][1] for i in range(3)):
            if probe.ON:
                probe.hit("aero.cfg_apply_at_cg")
        if self.rp_shift is not None:
            if probe.ON:
                probe.hit("aero.cfg_rp_shift")
        F = to_body(Fn, self.force_type)
        Fat = to_body(Fcg, self.force_type)

        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        rp = [self._c(P, f"metrics/aero-rp-{a}-in") for a in "xyz"]
        r = [IN_TO_FT * (cg[0] - rp[0]), IN_TO_FT * (rp[1] - cg[1]), IN_TO_FT * (cg[2] - rp[2])]
        if self.rp_shift is not None:
            dx = torch.as_tensor(self.rp_shift(get), dtype=torch.float64) * chord
            r = [r[0] - dx, r[1] + 0.0, r[2] - 0.0]

        Mmrc = [axis_sum(i, False) for i in range(3, 6)]
        if self.moment_type == "body":
            Mb = Mmrc
        elif self.moment_type == "stability":
            Mb = JM.mv(Ts2b, Mmrc)
        else:
            Mb = JM.mv(Tw2b, Mmrc)
        M = JM.add(Mb, JM.cross(r, F))
        if any(self.axes[i][1] for i in range(3)):
            F = JM.add(F, Fat)

        Fw = JM.mv(Tb2w, F)
        Fw = [-Fw[0], Fw[1], -Fw[2]]
        prev_lod = P.get("forces/lod-norm", z)
        cache["forces/lod-norm"] = torch.where(Fw[0].abs() > 0.0,
                                               (Fw[2] / torch.where(Fw[0] != 0, Fw[0], torch.ones_like(Fw[0]))).abs(),
                                               prev_lod)
        Fs = JM.mv(Tb2s, F)
        Fs = [-Fs[0], Fs[1], -Fs[2]]
        Ms = JM.mv(Tb2s, M)
        Mw = JM.mv(Tb2w, M)

        for f in self.post:
            v = f(get)
            if f.name:
                cache[f.name] = torch.as_tensor(v, dtype=torch.float64).expand_as(vt)
        for k, v in cache.items():
            P[k] = v
        for i, a in enumerate("xyz"):
            P[f"forces/fb{a}-aero-lbs"] = F[i]
            P[f"forces/fw{a}-aero-lbs"] = Fw[i]
            P[f"forces/fs{a}-aero-lbs"] = Fs[i]
            P[f"aero/M{a}-mrc-lbsft"] = Mmrc[i]
        for i, a in enumerate("lmn"):
            P[f"moments/{a}-aero-lbsft"] = M[i]
        for i, a in enumerate(("roll", "pitch", "yaw")):
            P[f"moments/{a}-stab-aero-lbsft"] = Ms[i]
            P[f"moments/{a}-wind-aero-lbsft"] = Mw[i]
        return P
