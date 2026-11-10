"""ic.py (FGInitialCondition driven by golden/driver.py's IC writes + FGPropagate::SetInitialState) vs CPU JSBSim
right after run_ic.

    python tests/test_ic.py --glibc          # CPU, torch transcendentals routed through glibc: must be bit-exact
    python tests/test_ic.py --device cuda    # CUDA libm: 1-ulp differences in sin/cos/atan2/pow, propagated

ICs: every aircraft IC of the golden runs (acN_ic: 3 altitude/speed grids at heading 0, and the duels' standard
openings with arbitrary lat/lon/heading) plus random ones (lat ±60°, lon ±180°, 1 000–40 000 ft, 150–600 kt, any
heading). Truth: a fresh CPU JSBSim per IC, set up by golden/driver.py's reset sequence up to run_ic() (no
engine start, no run()), properties read right after. During RunIC nothing integrates (dt = 0), so the propagate
state reported there is SetInitialState's, passed through one non-integrating FGPropagate::Run:
here set_initial_state() + propagate.step(integrate=False).
Checks: the IC wind (the ~1e-13 fps residue) and the position/attitude/velocity properties.
Result (0925, 281 ICs): --glibc bit for bit on every channel, the wind residue included. With CUDA libm: position
1 ulp, velocities ~1e-13 relative, the residue itself differs at the 1e-12 fps level (it is the rounding noise of
the Euler setters, so any 1-ulp change in sin/cos reshuffles it).
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gpufdm import ic as IC, propagate as PR  # noqa: E402
from gpufdm.golden_io import runs  # noqa: E402
from goldenpairs import compare  # noqa: E402
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "golden"))
import driver as D  # noqa: E402

WIND = [f"atmosphere/total-wind-{a}-fps" for a in ("north", "east", "down")]
EXACT = ([f"position/eci-{a}-ft" for a in "xyz"] + [f"position/ecef-{a}-ft" for a in "xyz"]
         + [f"velocities/eci-{a}-fps" for a in "xyz"] + [f"velocities/{a}-fps" for a in "uvw"]
         + [f"velocities/{a}-rad_sec" for a in ("p", "q", "r", "pi", "qi", "ri")]
         + [f"velocities/v-{a}-fps" for a in ("north", "east", "down")]
         + [f"Tl2b[{i},{j}]" for i in range(3) for j in range(3)] + ["position/radius-to-vehicle-ft"])
LIBM = (["position/lat-gc-rad", "position/long-gc-rad", "position/lat-geod-rad", "position/geod-alt-ft",
         "position/h-sl-ft"] + [f"attitude/{a}-rad" for a in ("phi", "theta", "psi")])


def truth(ics):
    rows = []
    for lat, lon, alt, psi, vc in ics:
        f = D.new_fdm()
        D.write_ic(f, lat, lon, alt, psi, vc)
        f.run_ic()
        r = {n: f[n] for n in WIND + EXACT + LIBM if "[" not in n}
        M = np.array(f.get_propagate().get_Tl2b()).reshape(3, 3)
        for i in range(3):
            for j in range(3):
                r[f"Tl2b[{i},{j}]"] = M[i, j]
        rows.append(r)
    return {n: torch.tensor([r[n] for r in rows], dtype=torch.float64) for n in rows[0]}


def ic_set(n_random=200, seed=0):
    ics = []
    data = os.path.dirname(runs()[0]) if runs() else ""
    for r in json.load(open(os.path.join(data, "manifest.json")))["runs"]:      # recorded runs only
        z = np.load(os.path.join(data, r["file"]))
        for k in ("ac0", "ac1"):
            if f"{k}_ic" in z.files:
                ics.append(tuple(float(x) for x in z[f"{k}_ic"]))
    rng = np.random.default_rng(seed)
    for _ in range(n_random):
        ics.append((rng.uniform(-60, 60), rng.uniform(-180, 180), rng.uniform(1000, 40000), rng.uniform(0, 360),
                    rng.uniform(150, 600)))
    return ics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--glibc", action="store_true", help="CPU; torch transcendentals through glibc; all exact")
    a = ap.parse_args()
    if a.glibc:
        import libm_glibc
        libm_glibc.patch_torch()
        a.device = "cpu"
    ics = ic_set()
    want = truth(ics)
    I = IC.resolve(torch.tensor(ics, dtype=torch.float64, device=a.device))
    P = IC.set_initial_state(I, {})
    z = torch.zeros_like(P["position/epa-rad"])
    for n in ("pidot", "qidot", "ridot"):
        P[f"accelerations/{n}-rad_sec2"] = z
    for n in ("uidot", "vidot", "widot"):
        P[f"accelerations/{n}-ft_sec2"] = z
    PR.step(P, 0.0, integrate=False)
    w = torch.stack([want[n] for n in WIND]).abs().max(0).values
    print(f"ICs {len(ics)}; JSBSim IC wind |w| max {float(w.max()):.2e} fps, nonzero in {int((w > 0).sum())}")
    if a.glibc:
        print("IC wind (the residue itself), bit for bit:")
        bad = compare(P, want, WIND, 0.0, dev=a.device)
        print("propagate state after RunIC, bit for bit:")
        bad += compare(P, want, EXACT + LIBM, 0.0, dev=a.device)
    else:
        print("IC wind (the residue itself; CUDA libm reshuffles its rounding noise):")
        bad = compare(P, want, WIND, 0.0, {"atmosphere/": 3e-12}, dev=a.device)
        print("propagate state after RunIC (libm: 1 ulp in, ~1e-13 relative out):")
        bad += compare(P, want, EXACT, 1e-12, {"velocities/v-": 1e-12, "velocities/u-": 1e-12, "velocities/w-": 1e-12,
                                               "velocities/pi": 1e-18, "velocities/qi": 1e-18, "velocities/ri": 1e-18,
                                               "Tl2b": 4e-15}, dev=a.device)
        bad += compare(P, want, LIBM, 1e-15, {"position/geod-alt-ft": 2e-8, "position/h-sl-ft": 2e-8,
                                              "attitude/": 4e-15}, dev=a.device,
                       periodic={"attitude/phi-rad": 2 * math.pi, "attitude/psi-rad": 2 * math.pi})
    # negative control: without the driver's theta/phi writes (psi only) the residue must come out different
    ic_t = torch.tensor(ics, dtype=torch.float64, device=a.device)
    In = IC.InitialCondition(ic_t[:, 0])
    In.set_latitude(ic_t[:, 0] * IC.degtorad)
    In.set_longitude(ic_t[:, 1] * IC.degtorad)
    In.set_altitude_asl(ic_t[:, 2])
    In.set_vcalibrated_kts(ic_t[:, 4])
    In.set_euler(2, ic_t[:, 3] * IC.degtorad)
    Pn = IC.set_initial_state(In, {})
    neg = compare(Pn, want, WIND[:2], 0.0, dev=a.device, quiet=True)
    print(f"negative control: psi-only IC fails {neg}")
    if len(neg) < 2:
        bad.append("negative control did not fail")
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
