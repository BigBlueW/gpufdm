"""FGMassBalance + the tank terms FGPropulsion hands it (JSBSim 1.3.1), batched in torch float64.

Port of models/FGMassBalance.cpp (Run, GetPointmassInertia, StructuralToBody) and FGPropulsion::GetTanksWeight /
GetTanksMoment / CalculateTankInertias, for what f16.xml declares: base inertia + empty weight + CG, one point mass
(pilot, no <form> → zero own inertia), 4 liquid fuel tanks without radius or drain location (so each tank's own
Ixx/Iyy/Izz is 0 and its CG is its <location>). No gas cells, no child FDMs.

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

from gpufdm.model import f16_root

inchtoft = 1.0 / 12.0
slugtolb = 32.174049
lbtoslug = 1.0 / slugtolb
_UNIT = {"IN": 1.0, "LBS": 1.0, "SLUG*FT2": 1.0}


def _num(el, tag):
    e = el.find(tag)
    if e is None:
        return 0.0
    u = e.get("unit")
    assert u is None or u in _UNIT, f"unit {u} for <{tag}> not handled"
    return float(e.text) * (_UNIT[u] if u else 1.0)


def _triplet(el):
    u = el.get("unit")
    assert u is None or u in _UNIT, u
    return [_num(el, a) for a in ("x", "y", "z")]


class Config:
    """Everything FGMassBalance / FGPropulsion read from f16.xml (python floats, exactly as parsed)."""

    def __init__(self, root=None):
        root = root if root is not None else f16_root()
        mb = root.find("mass_balance")
        ixx, iyy, izz = _num(mb, "ixx"), _num(mb, "iyy"), _num(mb, "izz")
        ixy, ixz, iyz = _num(mb, "ixy"), _num(mb, "ixz"), _num(mb, "iyz")
        if mb.get("negated_crossproduct_inertia") == "false":           # ReadInertiaMatrix
            self.baseJ = [[ixx, ixy, -ixz], [ixy, iyy, iyz], [-ixz, iyz, izz]]
        else:
            self.baseJ = [[ixx, -ixy, ixz], [-ixy, iyy, -iyz], [ixz, -iyz, izz]]
        self.empty = _num(mb, "emptywt")
        self.cg0 = next(_triplet(e) for e in mb.findall("location") if e.get("name") == "CG")
        self.pm = []
        for e in mb.findall("pointmass"):
            assert e.find("form") is None and e.find("ixx") is None, "point-mass own inertia not ported"
            self.pm.append((_num(e, "weight"), _triplet(e.find("location"))))
        self.tanks = []
        for t in root.find("propulsion").findall("tank"):
            assert t.find("drain_location") is None and t.find("radius") is None and t.find("grain_config") is None
            self.tanks.append((_triplet(t.find("location")), _num(t, "capacity")))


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
        contents = [P[tank_name(i)] for i in range(len(c.tanks))]
        cg_prev = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        zero = torch.zeros_like(contents[0])

        # FGPropulsion inputs (LoadInputs): GetXYZ() == location exactly (no drain point: d + f·0 == d)
        tanks_w = zero
        for x in contents:
            tanks_w = tanks_w + x
        tanks_m = [zero, zero, zero]
        for (loc, _), x in zip(c.tanks, contents):
            tanks_m = [tanks_m[a] + loc[a] * x for a in range(3)]            # GetXYZ() * GetContents()
        tankJ = [[zero] * 3 for _ in range(3)]
        for (loc, _), x in zip(c.tanks, contents):
            tankJ = _madd(tankJ, _pm_inertia(lbtoslug * x, loc, cg_prev))
            # tankJ(i,i) += tank->GetIxx() etc. == += 0.0 (liquid tank without radius)

        # FGMassBalance::Run
        pm_w = 0.0
        for w, _ in c.pm:
            pm_w += w
        weight = c.empty + tanks_w + pm_w                    # + GasMass*slugtolb (0) + ChildFDMWeight (0)
        weight = weight + 0.0 * slugtolb + 0.0
        mass = lbtoslug * weight
        pm_m = [0.0, 0.0, 0.0]
        for w, loc in c.pm:
            pm_m = [pm_m[a] + w * loc[a] for a in range(3)]
        inv_w = 1.0 / weight
        cg = [((c.empty * c.cg0[a] + pm_m[a]) + tanks_m[a] + 0.0) * inv_w for a in range(3)]

        J = [[torch.full_like(zero, c.baseJ[i][j]) for j in range(3)] for i in range(3)]
        J = _madd(J, _pm_inertia(lbtoslug * c.empty, c.cg0, cg))
        pmJ = [[zero] * 3 for _ in range(3)]
        for w, loc in c.pm:
            pmJ = _madd(pmJ, _pm_inertia(lbtoslug * w, loc, cg))
            # += pm->GetPointMassInertia(): all zeros (ReadInertiaMatrix of an element without ixx...: ±0.0)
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
            P[f"inertia/cg-{ax}-in"] = cg[a]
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
