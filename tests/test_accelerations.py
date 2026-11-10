"""inertial.py + accelerations.py (FGAircraft sum, FGAccelerations) vs JSBSim 1.3.1, frame by frame.

    python tests/test_accelerations.py [--device cuda] [--every 5]

At frame k: forces/moments (aero, prop) and the propagate state of frame k; J and Jinv from massbalance.py fed with
frame k−1 tank contents and CG (its own test shows that is bit-exact); gravity from inertial.py on frame k's ECEF
position. The one input the golden cannot give exactly is Ti2b (the ECI attitude quaternion is not a property):
it is rebuilt as Tec2b · Ti2ec(epa), which is off by an ulp or so. Hence the tolerances: relative 1e-12, with absolute
floors in the units of each channel for components that pass through zero.
Force/moment totals don't depend on Ti2b and are checked bit for bit; gravity to 4e-15 (libm sin/atan2).
Result (0925, 67 537 frames): p/q/r dot and idot bit-exact; u/v/w dot within 6e-14 ft/s² (the Ti2b rebuild).
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpufdm import accelerations as ACC, inertial, massbalance as MB  # noqa: E402
from gpufdm import jsbmath as JM  # noqa: E402
from goldenpairs import compare, load_lagged  # noqa: E402

CUR = (["position/ecef-x-ft", "position/ecef-y-ft", "position/ecef-z-ft", "position/eci-x-ft", "position/eci-y-ft",
        "position/eci-z-ft", "position/epa-rad", "inertia/mass-slugs"]
       + [f"velocities/{a}-rad_sec" for a in ("p", "q", "r", "pi", "qi", "ri")]
       + [f"velocities/{a}-fps" for a in "uvw"]
       + [f"forces/fb{a}-{s}-lbs" for a in "xyz" for s in ("aero", "prop")]
       + [f"moments/{a}-{s}-lbsft" for a in "lmn" for s in ("aero", "prop")]
       + [f"Tec2b[{i},{j}]" for i in range(3) for j in range(3)])
PREV = [MB.tank_name(i) for i in range(4)] + ["inertia/cg-x-in", "inertia/cg-y-in", "inertia/cg-z-in"]
EXACT = (["accelerations/gravity-ft_sec2"] + [f"forces/fb{a}-total-lbs" for a in "xyz"]
         + [f"moments/{a}-total-lbsft" for a in "lmn"])
OUT = ([f"accelerations/{a}dot-rad_sec2" for a in "pqr"] + [f"accelerations/{a}idot-rad_sec2" for a in "pqr"]
       + [f"accelerations/{a}dot-ft_sec2" for a in "uvw"] + [f"accelerations/{a}idot-ft_sec2" for a in "uvw"]
       + [f"forces/fb{a}-weight-lbs" for a in "xyz"])
ATOL = {"accelerations/p": 1e-13, "accelerations/q": 1e-13, "accelerations/r": 1e-13, "accelerations/u": 1e-11,
        "accelerations/v": 1e-11, "accelerations/w": 1e-11, "forces/fb": 1e-9}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    C = load_lagged({0: CUR + EXACT + OUT, 1: PREV}, every=a.every, kmin=1)
    C = {k: v.to(a.device) for k, v in C.items()}
    P = {n: C[(0, n)] for n in CUR}
    for n in PREV:
        P[n] = C[(1, n)]
    N = P["position/epa-rad"].numel()
    MB.step(P)
    assert torch.equal(P["inertia/mass-slugs"], C[(0, "inertia/mass-slugs")])
    inertial.step(P)
    ACC.aircraft_step(P)
    epa = P["position/epa-rad"]
    ce, se, z, o = torch.cos(epa), torch.sin(epa), torch.zeros_like(epa), torch.ones_like(epa)
    Ti2ec = [[ce, se, z], [-se, ce, z], [z, z, o]]
    Tec2b = [[P[f"Tec2b[{i},{j}]"] for j in range(3)] for i in range(3)]
    for key, M in (("_prop/Ti2b", JM.mm(Tec2b, Ti2ec)), ("_prop/Tec2b", Tec2b), ("_prop/Tec2i", JM.tr(Ti2ec))):
        for i in range(3):
            for j in range(3):
                P[f"{key}[{i},{j}]"] = M[i][j]
    ACC.step(P)
    want = {n: C[(0, n)] for n in EXACT + OUT}
    print(f"frames {N}")
    print("force/moment sums (bit-exact) and gravity (J2 via sin(atan2): 1 ulp of libm allowed):")
    bad = compare(P, want, EXACT[1:], 0.0, dev=a.device)
    bad += compare(P, want, EXACT[:1], 4e-15, dev=a.device)
    print("through the rebuilt Ti2b:")
    bad += compare(P, want, OUT, 1e-12, ATOL, dev=a.device)
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
