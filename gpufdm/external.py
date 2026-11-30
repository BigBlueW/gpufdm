"""FGExternalReactions + FGExternalForce (JSBSim 1.3.1), batched.

Each <force> has a direction (normalised at load; the components are the properties external_reactions/<name>/x,y,z),
a magnitude (the property external_reactions/<name>/magnitude, or a <function>), a location and a frame: BODY (or
none), LOCAL (Tl2b), WIND (Tw2b) or INERTIAL (Ti2b). A <moment> has external_reactions/<name>/l,m,n and
magnitude-lbsft. FGForce::GetBodyForces: vFb = T·vFn, vM = vMn + StructuralToBody(location) × vFb, summed into
forces/fb{x,y,z}-external-lbs and moments/{l,m,n}-external-lbsft (only bound when the aircraft has any).
The magnitudes are 0 unless something writes them (the F-16's hook and pushback systems leave them at 0 in the air).
"""
import torch

from gpufdm import jsbmath as JM
from gpufdm import probe
from gpufdm import units as U
from gpufdm.xmlfn import Function

IN2FT = 1.0 / 12.0


class _Item:
    def __init__(self, el, kind, device=None):
        self.kind = kind
        self.name = el.get("name")
        base = "external_reactions/" + self.name
        frame = el.get("frame") or "BODY"
        self.frame = {"BODY": None, "LOCAL": "Tl2b", "WIND": "_aux/Tw2b", "INERTIAL": "_prop/Ti2b"}.get(frame)
        d = U.triplet(el.find("direction"), "IN")
        mag = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) ** 0.5       # FGColumnVector3::Magnitude, then *= 1/Mag
        if mag != 0.0:
            d = [x * (1.0 / mag) for x in d]
        self.dir0 = d
        comps = ("x", "y", "z") if kind == "force" else ("l", "m", "n")
        self.dir_props = [f"{base}/{c}" for c in comps]
        fe = el.find("function")
        self.fn = Function(fe, device) if fe is not None else None
        self.mag_prop = base + ("/magnitude" if kind == "force" else "/magnitude-lbsft")
        self.loc = U.triplet(el.find("location"), "IN") if kind == "force" else [0.0, 0.0, 0.0]
        self.loc_props = [f"{base}/location-{a}-in" for a in "xyz"] if kind == "force" else None

    def _T(self, P):
        if self.frame is None:
            return None
        if self.frame == "Tl2b":
            return [[P[f"Tl2b[{i},{j}]"] for j in range(3)] for i in range(3)]
        return [[P[f"{self.frame}[{i},{j}]"] for j in range(3)] for i in range(3)]

    def body(self, P, like):
        mag = torch.as_tensor(self.fn(lambda n: P[n]), dtype=torch.float64).expand_as(like) if self.fn is not None \
            else (P[self.mag_prop] if self.mag_prop in P else torch.zeros_like(like))
        d = [P[k] if k in P else torch.full_like(like, v) for k, v in zip(self.dir_props, self.dir0)]
        v = [mag * d[0], mag * d[1], mag * d[2]]
        if probe.ON:
            probe.hit("ext.nonzero_magnitude", mag != 0.0)
        if self.frame is not None:
            if probe.ON:
                probe.hit("ext.cfg_rotated_frame")
        T = self._T(P)
        z = torch.zeros_like(like)
        if self.kind == "force":
            Fb = v if T is None else JM.mv(T, v)
            Mn = [z, z, z]
            loc = [P[k] if k in P else c for k, c in zip(self.loc_props, self.loc)]
        else:
            Fb = [z, z, z]                                   # vFn stays (0, 0, 0): T·0
            Mn = v if T is None else JM.mv(T, v)
            loc = self.loc
        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        r = [IN2FT * (cg[0] - loc[0]), IN2FT * (loc[1] - cg[1]), IN2FT * (cg[2] - loc[2])]
        return Fb, JM.add(Mn, JM.cross(r, Fb))


class ExternalReactions:
    def __init__(self, root, device=None):
        el = root.find("external_reactions")
        self.items = []
        if el is not None:
            self.items = [_Item(f, "force", device) for f in el.findall("force")] + \
                         [_Item(m, "moment", device) for m in el.findall("moment")]
            assert not el.findall("function"), "external_reactions pre/post functions not ported"

    def step(self, P):
        if not self.items:
            return
        like = P["inertia/cg-x-in"]
        F = [torch.zeros_like(like) for _ in range(3)]
        M = [torch.zeros_like(like) for _ in range(3)]
        for it in self.items:
            Fb, Mb = it.body(P, like)
            F = JM.add(F, Fb)
            M = JM.add(M, Mb)
        for i, a in enumerate("xyz"):
            P[f"forces/fb{a}-external-lbs"] = F[i]
        for i, a in enumerate("lmn"):
            P[f"moments/{a}-external-lbsft"] = M[i]
