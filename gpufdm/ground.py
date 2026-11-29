"""FGGroundReactions in the air: no forces (gpufdm flies in the air only), but each contact's height above the
ground, which JSBSim updates every frame (FGLGear::GetBodyForces computes it before it knows it is airborne).

Per <contact> of <ground_reactions>, numbered in document order across both kinds: BOGEY → gear/unit[i]/AGL-ft,
STRUCTURE (or anything else) → contact/unit[i]/AGL-ft. AGL = max(height, 0) with height the default ground
callback's geodetic altitude of LocalToLocation(Tb2l · Ts2b · (location − CG)), Ts2b = diag(−1, 1, −1)/12.
A row that would be in contact (height < 0) is outside what gpufdm models; tools/vs_jsbsim.py stops comparing it.
"""
import torch

from gpufdm import inertial
from gpufdm import jsbmath as JM
from gpufdm import units as U
from gpufdm.props import indexed

INCHTOFT = 1.0 / 12.0
TS2B = [[-INCHTOFT, 0., 0.], [0., INCHTOFT, 0.], [0., 0., -INCHTOFT]]


class GroundReactions:
    def __init__(self, root):
        self.units = []
        self.names = ()
        gr = root.find("ground_reactions")
        if gr is None:
            return
        for i, c in enumerate(gr.findall("contact")):
            kind = "gear/unit" if c.get("type") == "BOGEY" else "contact/unit"
            loc = U.triplet(c.find("location"), "IN")
            self.units.append((indexed(kind, i) + "/AGL-ft", loc))
        self.names = tuple(n for n, _ in self.units)

    def step(self, P):
        if not self.units:
            return
        ecef = [P[f"position/ecef-{a}-ft"] for a in "xyz"]
        L = JM.location(ecef, inertial.ELLIPSE)
        Tl2b = [[P[f"Tl2b[{i},{j}]"] for j in range(3)] for i in range(3)]
        Tb2l = JM.tr(Tl2b)
        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        for name, loc in self.units:
            body = JM.mv(TS2B, [loc[0] - cg[0], loc[1] - cg[1], loc[2] - cg[2]])
            local = JM.mv(Tb2l, body)
            gear = JM.add(JM.mv(L["Tl2ec"], local), ecef)                 # FGLocation::LocalToLocation
            h = inertial.altitude_agl(JM.location(gear, inertial.ELLIPSE))
            P[name] = torch.clamp(h, min=0.0)
