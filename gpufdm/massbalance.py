"""FGMassBalance + the tank terms FGPropulsion hands it (JSBSim 1.3.1), batched in torch float64.

Port of models/FGMassBalance.cpp (Run, GetPointmassInertia, StructuralToBody, the point-mass shapes) and
FGPropulsion::GetTanksWeight / GetTanksMoment / CalculateTankInertias: base inertia + empty weight + CG, point masses
(weight and location read from their properties every frame; own inertia from <form> tube / cylinder / sphere /
ball or <ixx>…), fuel tanks with drain location (GetXYZ moves from the drain point to the tank CG with the contents)
and radius ("shrinking snowball" inertia). Units through gpufdm.units (JSBSim's table). No gas cells, no child FDMs.

Timing (FGFDMExec::LoadInputs(eMassBalance) runs before FGMassBalance::Run, and Propulsion burns fuel *after* it):
  - tank weight, moment and inertia use the tank contents left by the previous frame's propulsion
    (propulsion/tank[i]/contents-lbs as P holds them when this runs), and
  - the tank inertia is computed in LoadInputs, i.e. with the **previous frame's CG** (StructuralToBody uses the
    member vXYZcg, which Run has not updated yet). The empty-weight and point-mass terms use the new CG.
Reads:  propulsion/tank[i]/contents-lbs (i = 0 is "propulsion/tank/contents-lbs"), inertia/cg-{x,y,z}-in (previous).
Writes: inertia/{mass-slugs, weight-lbs, empty-weight-lbs, cg-x/y/z-in, ixx/iyy/izz/ixy/ixz/iyz-slugs_ft2},
        _mb/J[i,j] and _mb/Jinv[i,j] (FGMassBalance::GetJ / GetJinv, needed by FGAccelerations).
"""
import torch

from gpufdm import units as U
from gpufdm.model import f16_root
from gpufdm.props import indexed

inchtoft = 1.0 / 12.0
slugtolb = 32.174049
lbtoslug = 1.0 / slugtolb


def _read_inertia(el):
    """ReadInertiaMatrix (FGMassBalance.cpp): structural products → body frame."""
    ixx, iyy, izz, ixy, ixz, iyz = (U.number(el, k, "SLUG*FT2", 0.0) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz"))
    if el.get("negated_crossproduct_inertia") == "false":
        return [[ixx, ixy, -ixz], [ixy, iyy, iyz], [-ixz, iyz, izz]]
    return [[ixx, -ixy, ixz], [-ixy, iyy, -iyz], [ixz, -iyz, izz]]


class PointMass:
    def __init__(self, el, i):
        self.i = i
        self.weight = U.number(el, "weight", "LBS")
        self.loc = U.triplet(el.find("location"), "IN")
        form = el.find("form")
        self.shape, self.radius, self.length, self.J = None, 0.0, 0.0, None
        if form is not None:
            self.shape = form.get("shape")
            self.radius = U.number(form, "radius", "FT", 0.0)
            self.length = U.number(form, "length", "FT", 0.0)
            assert self.shape in ("tube", "cylinder", "sphere", "ball"), self.shape
        else:
            self.J = _read_inertia(el)
        self.p_w = indexed("inertia/pointmass-weight-lbs", i)
        self.p_loc = [indexed(f"inertia/pointmass-location-{a}-inches", i) for a in "XYZ"]

    def own_inertia(self, w):
        """PointMass::CalculateShapeInertia with the current weight (SetPointMassWeight recomputes it), or the
        <ixx>… matrix of a point mass without <form>; diagonal entries only for shapes."""
        if self.shape is None:
            return self.J
        r, length = self.radius, self.length
        if self.shape == "tube":
            xx = (w / (slugtolb)) * r * r
            yy = (w / (slugtolb * 12)) * (6 * r * r + length * length)
            zz = yy
        elif self.shape == "cylinder":
            xx = (w / (slugtolb * 2)) * r * r
            yy = (w / (slugtolb * 12)) * (3 * r * r + length * length)
            zz = yy
        elif self.shape == "sphere":
            xx = (w / (slugtolb * 3)) * r * r * 2
            yy = zz = xx
        else:
            xx = (w / (slugtolb * 5)) * r * r * 2
            yy = zz = xx
        return [[xx, 0.0, 0.0], [0.0, yy, 0.0], [0.0, 0.0, zz]]


class Config:
    """Everything FGMassBalance / FGPropulsion read from the aircraft file (python floats, exactly as parsed)."""

    def __init__(self, root=None, tanks=None):
        root = root if root is not None else f16_root()
        mb = root.find("mass_balance")
        self.baseJ = _read_inertia(mb)
        self.empty = U.number(mb, "emptywt", "LBS", 0.0)
        self.cg0 = [0.0, 0.0, 0.0]
        for e in mb.findall("location"):
            if e.get("name") == "CG":
                self.cg0 = U.triplet(e, "IN")
        self.pm = [PointMass(e, i) for i, e in enumerate(mb.findall("pointmass"))]
        if tanks is None:                               # gpufdm.propulsion.Tank objects
            from gpufdm.propulsion import Tank
            prop = root.find("propulsion")
            tanks = [Tank(t, i) for i, t in enumerate(prop.findall("tank"))] if prop is not None else []
        self.tanks = tanks
        assert root.find("buoyant_forces") is None or not len(root.find("buoyant_forces")), "gas cells not ported"


def _s2b(r, cg):
    """StructuralToBody(r) with the given CG (each component a tensor or float)."""
    return [inchtoft * (cg[0] - r[0]), inchtoft * (r[1] - cg[1]), inchtoft * (cg[2] - r[2])]


def _pm_inertia(mass_sl, r, cg):
    """FGMassBalance::GetPointmassInertia(mass_sl, r) → 3×3 (list of lists)."""
    v = _s2b(r, cg)
    sv = [mass_sl * v[0], mass_sl * v[1], mass_sl * v[2]]
    xx, yy, zz = sv[0] * v[0], sv[1] * v[1], sv[2] * v[2]
    xy, xz, yz = -sv[0] * v[1], -sv[0] * v[2], -sv[1] * v[2]
    return [[yy + zz, xy, xz], [xy, xx + zz, yz], [xz, yz, xx + yy]]


def _madd(A, B):
    return [[A[i][j] + B[i][j] for j in range(3)] for i in range(3)]


def tank_name(i):
    return "propulsion/tank/contents-lbs" if i == 0 else f"propulsion/tank[{i}]/contents-lbs"


class MassBalance:
    def __init__(self, cfg=None):
        self.c = cfg or Config()

    def step(self, P):
        c = self.c
        cg_prev = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        zero = torch.zeros_like(cg_prev[0])
        contents = [P[tank_name(t.i)] for t in c.tanks]

        # FGPropulsion inputs (LoadInputs, before Run: the previous frame's CG for the tank inertia)
        tanks_w = 0.0                                                      # GetTanksWeight
        for x in contents:
            tanks_w = tanks_w + x
        tanks_m = [zero, zero, zero]                                       # GetTanksMoment
        tankJ = [[zero] * 3 for _ in range(3)]                             # CalculateTankInertias
        for t, x in zip(c.tanks, contents):
            xyz = t.xyz(x)
            tanks_m = [tanks_m[a] + xyz[a] * x for a in range(3)]
            tankJ = _madd(tankJ, _pm_inertia(lbtoslug * x, xyz, cg_prev))
            ixx, iyy, izz = t.inertia(x)
            tankJ[0][0] = tankJ[0][0] + ixx
            tankJ[1][1] = tankJ[1][1] + iyy
            tankJ[2][2] = tankJ[2][2] + izz

        # point masses: weight and location are properties (writable)
        pm = []
        for m in c.pm:
            w = P[m.p_w] if m.p_w in P else m.weight
            loc = [P[k] if k in P else v for k, v in zip(m.p_loc, m.loc)]
            pm.append((m, w, loc))

        # FGMassBalance::Run
        pm_w = 0.0                                                          # GetTotalPointMassWeight
        for _, w, _ in pm:
            pm_w = pm_w + w
        weight = c.empty + tanks_w + pm_w                    # + GasMass*slugtolb (0) + ChildFDMWeight (0)
        weight = weight + 0.0 * slugtolb + 0.0
        weight = weight + zero if not torch.is_tensor(weight) else weight
        mass = lbtoslug * weight
        pm_m = [0.0, 0.0, 0.0]                                              # GetPointMassMoment
        for _, w, loc in pm:
            pm_m = [pm_m[a] + w * loc[a] for a in range(3)]
        inv_w = 1.0 / weight
        cg = [((c.empty * c.cg0[a] + pm_m[a]) + tanks_m[a] + 0.0) * inv_w for a in range(3)]

        J = [[torch.full_like(zero, c.baseJ[i][j]) for j in range(3)] for i in range(3)]
        J = _madd(J, _pm_inertia(lbtoslug * c.empty, c.cg0, cg))
        if pm:                                                              # CalculatePMInertias
            pmJ = [[zero] * 3 for _ in range(3)]
            for m, w, loc in pm:
                pmJ = _madd(pmJ, _pm_inertia(lbtoslug * w, loc, cg))
                own = m.own_inertia(w)
                pmJ = [[pmJ[i][j] + own[i][j] for j in range(3)] for i in range(3)]
            J = _madd(J, pmJ)
        J = _madd(J, tankJ)
        # += GasInertia (zero matrix): exact no-op

        Ixx, Iyy, Izz = J[0][0], J[1][1], J[2][2]
        Ixy, Ixz, Iyz = -J[0][1], -J[0][2], -J[1][2]
        k1 = (Iyy * Izz - Iyz * Iyz)
        k2 = (Iyz * Ixz + Ixy * Izz)
        k3 = (Ixy * Iyz + Iyy * Ixz)
        denom = 1.0 / (Ixx * k1 - Ixy * k2 - Ixz * k3)
        k1, k2, k3 = k1 * denom, k2 * denom, k3 * denom
        k4 = (Izz * Ixx - Ixz * Ixz) * denom
        k5 = (Ixy * Ixz + Iyz * Ixx) * denom
        k6 = (Ixx * Iyy - Ixy * Ixy) * denom
        Jinv = [[k1, k2, k3], [k2, k4, k5], [k3, k5, k6]]

        P["inertia/weight-lbs"] = weight
        P["inertia/mass-slugs"] = mass
        P["inertia/empty-weight-lbs"] = torch.full_like(zero, c.empty)
        for a, ax in enumerate("xyz"):
            P[f"inertia/cg-{ax}-in"] = cg[a] if torch.is_tensor(cg[a]) else torch.full_like(zero, cg[a])
        P["inertia/ixx-slugs_ft2"], P["inertia/iyy-slugs_ft2"], P["inertia/izz-slugs_ft2"] = Ixx, Iyy, Izz
        P["inertia/ixy-slugs_ft2"] = -J[0][1]
        P["inertia/ixz-slugs_ft2"] = J[0][2]          # FGMassBalance::GetIxz returns +mJ(1,3) (no minus sign)
        P["inertia/iyz-slugs_ft2"] = -J[1][2]
        for i in range(3):
            for j in range(3):
                P[f"_mb/J[{i},{j}]"] = J[i][j]
                P[f"_mb/Jinv[{i},{j}]"] = Jinv[i][j]


_default = {}


def step(P):
    if "mb" not in _default:
        _default["mb"] = MassBalance()
    _default["mb"].step(P)
