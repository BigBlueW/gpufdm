"""FGAerodynamics for a lift/drag/side + body-moment model (the f16.xml case), batched.

Inputs read through P: aero/qbar-psf, aero/alpha-rad, aero/beta-rad, velocities/vt-fps and whatever the
aero functions reference (fcs/*-pos-rad, velocities/mach, velocities/{p,q,r}-aero-rad_sec, aero/h_b-mac-ft, ...).
Outputs written to P: every aero/coefficient/* and aero/function/*, aero/bi2vel, aero/ci2vel,
forces/fb{x,y,z}-aero-lbs (GetForces, body), moments/{l,m,n}-aero-lbsft (about the CG: MRC moments + r × F with
r = StructuralToBody(AERORP) at the current CG), and "aero/M{x,y,z}-mrc-lbsft" (GetMoments_MRC).
Wind→body uses the auxiliary's _aux/Tw2b[i,j] when present (that is what JSBSim uses), else builds it from α, β.
"""
import torch

from gpufdm import jsbmath as JM
from gpufdm.xmlfn import Function

FORCE_AXES = ("DRAG", "SIDE", "LIFT")
MOMENT_AXES = ("ROLL", "PITCH", "YAW")
IN_TO_FT = 1.0 / 12.0


def metrics_constants(root):
    m = root.find("metrics")

    def val(tag):
        e = m.find(tag)
        return float(e.text) if e is not None else 0.0
    return {"metrics/Sw-sqft": val("wingarea"), "metrics/bw-ft": val("wingspan"), "metrics/cbarw-ft": val("chord"),
            "metrics/Sh-sqft": val("htailarea"), "metrics/lh-ft": val("htailarm"),
            "metrics/Sv-sqft": val("vtailarea"), "metrics/lv-ft": val("vtailarm")}


class Aerodynamics:
    def __init__(self, root, device=None):
        aero = root.find("aerodynamics")
        self.consts = metrics_constants(root)
        self.pre = [Function(f, device) for f in aero.findall("function")]
        self.axes = {}
        for ax in aero.findall("axis"):
            name = ax.get("name")
            assert name in FORCE_AXES + MOMENT_AXES, f"axis {name} not supported (only LIFT/DRAG/SIDE + ROLL/PITCH/YAW)"
            self.axes[name] = [Function(f, device) for f in ax.findall("function")]
        rp = [e for e in root.find("metrics").findall("location") if e.get("name") == "AERORP"][0]
        assert rp.get("unit", "IN") == "IN"
        self.rp = [float(rp.find(k).text) for k in ("x", "y", "z")]
        self.span = self.consts["metrics/bw-ft"]
        self.chord = self.consts["metrics/cbarw-ft"]

    def step(self, P):
        cache = {}

        def get(name):
            if name in cache:
                return cache[name]
            if name in self.consts:
                return torch.as_tensor(self.consts[name], dtype=torch.float64)
            return P[name]

        vt = P["velocities/vt-fps"]
        twovel = 2.0 * vt
        safe = torch.where(twovel != 0, twovel, torch.ones_like(twovel))
        # JSBSim keeps the previous value when vt == 0; a fresh batch has none, so use 0 there.
        cache["aero/bi2vel"] = torch.where(twovel != 0, JM.rdiv(self.span, safe), torch.zeros_like(vt))
        cache["aero/ci2vel"] = torch.where(twovel != 0, JM.rdiv(self.chord, safe), torch.zeros_like(vt))
        for f in self.pre:
            cache[f.name] = f(get)
        sums = {}
        for axis, funcs in self.axes.items():
            tot = torch.zeros_like(vt)
            for f in funcs:
                v = f(get)
                cache[f.name] = v
                tot = tot + v
            sums[axis] = tot

        # wind axes → body: F_body = Tw2b · (-D, S, -L)
        if "_aux/Tw2b[0,0]" in P:
            Tw2b = [[P[f"_aux/Tw2b[{i},{j}]"] for j in range(3)] for i in range(3)]
        else:
            a, b = P["aero/alpha-rad"], P["aero/beta-rad"]
            ca, sa, cb, sb = torch.cos(a), torch.sin(a), torch.cos(b), torch.sin(b)
            z = torch.zeros_like(a)
            Tw2b = [[ca * cb, -ca * sb, -sa], [sb, cb, z], [sa * cb, -sa * sb, ca]]
        fw = [-sums["DRAG"], sums["SIDE"], -sums["LIFT"]]
        F = JM.mv(Tw2b, fw)
        Mmrc = [sums["ROLL"], sums["PITCH"], sums["YAW"]]

        # moments about the CG: M = M_mrc + r × F, r = StructuralToBody(AERORP) (FGMassBalance, current CG)
        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        ift = 1.0 / 12.0
        r = [ift * (cg[0] - self.rp[0]), ift * (self.rp[1] - cg[1]), ift * (cg[2] - self.rp[2])]
        M = JM.add(Mmrc, JM.cross(r, F))

        if "_aux/Tb2w[0,0]" in P:
            Tb2w = [[P[f"_aux/Tb2w[{i},{j}]"] for j in range(3)] for i in range(3)]
        else:
            Tb2w = [[Tw2b[j][i] for j in range(3)] for i in range(3)]
        Fw = JM.mv(Tb2w, F)
        Fw = [-Fw[0], Fw[1], -Fw[2]]
        prev_lod = P.get("forces/lod-norm", torch.zeros_like(Fw[0]))
        P["forces/lod-norm"] = torch.where(Fw[0].abs() > 0.0, (Fw[2] / torch.where(Fw[0] != 0, Fw[0], torch.ones_like(Fw[0]))).abs(), prev_lod)
        for i, a in enumerate("xyz"):
            P[f"forces/fw{a}-aero-lbs"] = Fw[i]

        for k, v in cache.items():
            P[k] = v
        for i, a in enumerate("xyz"):
            P[f"forces/fb{a}-aero-lbs"] = F[i]
            P[f"aero/M{a}-mrc-lbsft"] = Mmrc[i]
        for i, a in enumerate("lmn"):
            P[f"moments/{a}-aero-lbsft"] = M[i]
        return P
