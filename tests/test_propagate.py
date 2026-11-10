"""propagate.py (FGPropagate::Run) vs JSBSim 1.3.1: one step from golden frame k−1 to frame k.

    python tests/test_propagate.py [--device cuda] [--every 5]

State at k−1 from the golden: pqr_i, ECI position and velocity, epa; derivative inputs pqr_i-dot and uvw_i-dot of
frame k−1 (FGAccelerations ran at the end of k−1); histories: ECI velocity at k−2, k−3 (AB3) and uvw_i-dot at k−2
(AB2). Only frames k ≥ 4 (the histories are seeded by InitializeDerivatives at reset).
The ECI attitude quaternion is not a property; it is rebuilt from Ti2b = Tec2b · Ti2ec(epa) at k−1. JSBSim only
renormalises q when ||q| − 1| ≥ 1e-10, so Ti2b = |q|²·R is not a rotation: rebuild_quat() takes |q|² into account
(the plain FGMatrix33::GetQuaternion would be off by ~1e-10 and so would everything downstream).
  - ECI position/velocity, ECEF location, epa, pqr_i: bit for bit (AB3/AB2 with the exact histories);
  - geodesy (lat/lon/altitudes): 1 ulp of libm atan/atan2/cos, torch CPU sqrt — see LIBM;
  - attitude, uvw, pqr, NED/ECEF velocity, Tl2b go through the rebuilt quaternion: 1e-12 relative plus small
    absolute floors for components that cross zero.
Result (0925, 67 529 frames, CUDA): translational state bit-exact, geod-alt exact, lat/lon ≤ 1 ulp, h-sl ≤ 7.5e-9 ft,
uvw ≤ 1e-12 fps, attitude ≤ 1.4e-14 rad.
Negative controls (asserted to fail): a wrong AB3 history; dt·0.999.
"""
import argparse
import math
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpufdm import jsbmath as JM, propagate as PR  # noqa: E402
from goldenpairs import compare, load_lagged  # noqa: E402

PQRI = [f"velocities/{a}i-rad_sec" for a in "pqr"]
RI = [f"position/eci-{a}-ft" for a in "xyz"]
VI = [f"velocities/eci-{a}-fps" for a in "xyz"]
PQRIDOT = [f"accelerations/{a}idot-rad_sec2" for a in "pqr"]
UVWIDOT = [f"accelerations/{a}idot-ft_sec2" for a in "uvw"]
TEC2B = [f"Tec2b[{i},{j}]" for i in range(3) for j in range(3)]
EXACT = RI + VI + ["position/epa-rad"] + [f"position/ecef-{a}-ft" for a in "xyz"] + PQRI
# geodesy: atan/atan2/cos (libm: CUDA and glibc can differ by 1 ulp) and torch's CPU float64 sqrt (not always
# correctly rounded: 589 / 67 529 samples 1 ulp off; CUDA and numpy are exact). Altitudes subtract two ~2e7 ft
# numbers, so one ulp of the Earth radius (3.7e-9 ft) shows up as absolute error.
LIBM = ["position/lat-gc-rad", "position/long-gc-rad", "position/lat-gc-deg", "position/long-gc-deg",
        "position/lat-geod-rad", "position/lat-geod-deg", "position/geod-alt-ft", "position/h-sl-ft",
        "position/h-agl-ft", "position/radius-to-vehicle-ft"]
LIBM_ATOL = {"position/geod-alt-ft": 2e-8, "position/h-sl-ft": 2e-8, "position/h-agl-ft": 2e-8}
APPROX = ([f"velocities/{a}-fps" for a in "uvw"] + [f"velocities/{a}-rad_sec" for a in "pqr"]
          + [f"velocities/v-{a}-fps" for a in ("north", "east", "down")] + ["velocities/h-dot-fps"]
          + [f"attitude/{a}-rad" for a in ("phi", "theta", "psi")] + [f"attitude/{a}-deg" for a in ("phi", "theta", "psi")]
          + [f"velocities/ecef-{a}-fps" for a in "xyz"] + [f"Tl2b[{i},{j}]" for i in range(3) for j in range(3)])
ATOL = {"velocities/v": 1e-11, "velocities/u": 1e-11, "velocities/w": 1e-11, "velocities/p": 1e-14,
        "velocities/q": 1e-14, "velocities/r": 1e-14, "velocities/h-dot": 1e-11, "velocities/ecef": 1e-11,
        "attitude/phi-rad": 1e-13, "attitude/theta-rad": 1e-13, "attitude/psi-rad": 1e-13,
        "attitude/phi-deg": 1e-11, "attitude/theta-deg": 1e-11, "attitude/psi-deg": 1e-11, "Tl2b": 1e-14}
PERIODIC = {"attitude/phi-rad": 2 * math.pi, "attitude/psi-rad": 2 * math.pi, "attitude/phi-deg": 360.0,
            "attitude/psi-deg": 360.0}


def rebuild_quat(M):
    """Test-only: recover q from M = quat_T(q) when |q| != 1. JSBSim renormalises only when ||q| − 1| ≥ 1e-10, so the
    golden Ti2b is |q|²·R, not a rotation; FGMatrix33::GetQuaternion assumes |q| = 1 and would be off by ~1e-10.
    |q|² = n = ||M||_F / √3; then the largest-diagonal extraction with n in place of 1."""
    ss = sum(M[i][j] * M[i][j] for i in range(3) for j in range(3))
    n = torch.sqrt(ss / 3.0)
    d = [n + M[0][0] + M[1][1] + M[2][2], n + M[0][0] - M[1][1] - M[2][2],
         n - M[0][0] + M[1][1] - M[2][2], n - M[0][0] - M[1][1] + M[2][2]]          # = 4 q_k²
    a, b, c = M[1][2] - M[2][1], M[2][0] - M[0][2], M[0][1] - M[1][0]                 # 4 q0 q1, 4 q0 q2, 4 q0 q3
    e, f, g = M[0][1] + M[1][0], M[0][2] + M[2][0], M[1][2] + M[2][1]                 # 4 q1 q2, 4 q1 q3, 4 q2 q3
    idx = torch.stack(d).argmax(0)
    s = [0.5 * torch.sqrt(x.clamp_min(0.0)) for x in d]
    c0 = [s[0], a / (4 * s[0]), b / (4 * s[0]), c / (4 * s[0])]
    c1 = [a / (4 * s[1]), s[1], e / (4 * s[1]), f / (4 * s[1])]
    c2 = [b / (4 * s[2]), e / (4 * s[2]), s[2], g / (4 * s[2])]
    c3 = [c / (4 * s[3]), f / (4 * s[3]), g / (4 * s[3]), s[3]]
    return [torch.where(idx == 0, c0[k], torch.where(idx == 1, c1[k], torch.where(idx == 2, c2[k], c3[k])))
            for k in range(4)]


def build_state(C, dev):
    P = {}
    for n in PQRI + RI + VI + PQRIDOT + UVWIDOT + ["position/epa-rad"]:
        P[n] = C[(1, n)].to(dev)
    for i in range(3):
        P[f"_prop/vel_h1[{i}]"] = C[(2, VI[i])].to(dev)
        P[f"_prop/vel_h2[{i}]"] = C[(3, VI[i])].to(dev)
        P[f"_prop/acc_h1[{i}]"] = C[(2, UVWIDOT[i])].to(dev)
    epa = P["position/epa-rad"]
    ce, se, z, o = torch.cos(epa), torch.sin(epa), torch.zeros_like(epa), torch.ones_like(epa)
    Ti2ec = [[ce, se, z], [-se, ce, z], [z, z, o]]
    Tec2b = [[C[(1, f"Tec2b[{i},{j}]")].to(dev) for j in range(3)] for i in range(3)]
    q = rebuild_quat(JM.mm(Tec2b, Ti2ec))
    qd = JM.quat_qdot(q, [P[n] for n in PQRI])
    for k in range(4):
        P[f"_prop/q[{k}]"], P[f"_prop/qdot[{k}]"] = q[k], qd[k]
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    C = load_lagged({0: EXACT + LIBM + APPROX, 1: PQRI + RI + VI + PQRIDOT + UVWIDOT + ["position/epa-rad"] + TEC2B,
                     2: VI + UVWIDOT, 3: VI}, every=a.every, kmin=4)
    want = {n: C[(0, n)] for n in EXACT + LIBM + APPROX}
    P = build_state(C, a.device)
    print(f"frames {P['position/epa-rad'].numel()}")
    PR.step(P)
    print("translational state, bit for bit:")
    bad = compare(P, want, EXACT, 0.0, dev=a.device)
    print("geodesy (1 ulp of libm / CPU sqrt; altitudes 2e-8 ft):")
    bad += compare(P, want, LIBM, 1e-15, LIBM_ATOL, dev=a.device)
    print("through the rebuilt ECI quaternion (1e-12 relative):")
    bad += compare(P, want, APPROX, 1e-12, ATOL, dev=a.device, periodic=PERIODIC)

    # negative controls
    Pn = build_state(C, a.device)
    for i in range(3):
        Pn[f"_prop/vel_h2[{i}]"] = Pn[f"_prop/vel_h1[{i}]"]           # wrong history → not AB3
    PR.step(Pn)
    n1 = compare(Pn, want, RI, 0.0, dev=a.device, quiet=True)
    Pn = build_state(C, a.device)
    PR.step(Pn, dt=PR.DT * 0.999)
    n2 = compare(Pn, want, ["position/epa-rad", "position/h-sl-ft"], 0.0, dev=a.device, quiet=True)
    print(f"negative controls: wrong AB3 history fails {n1}; dt·0.999 fails {n2}")
    if not n1 or not n2:
        bad.append("negative control did not fail")
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
