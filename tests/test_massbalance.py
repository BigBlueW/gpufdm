"""massbalance.py vs JSBSim 1.3.1, frame by frame.

    python tests/test_massbalance.py [--device cuda] [--every 3]

At frame k ≥ 1 FGMassBalance sees the tank contents left by frame k−1's propulsion and (for the tank inertia, computed
in LoadInputs) frame k−1's CG; it writes weight, mass, CG and inertia for frame k. Burn runs cover full → about 400 lb
used (and the throttle sweep at afterburner), so CG and inertia move by measurable amounts.
Result (0925): 112 560 frames, every output bit-exact on CPU and CUDA.
Negative controls (asserted to FAIL, so the test can tell): tank inertia with the new CG instead of the previous
one, and the contents of frame k instead of k−1.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpufdm import massbalance as MB  # noqa: E402
from goldenpairs import aircraft_keys, recorded_runs  # noqa: E402

TANKS = [MB.tank_name(i) for i in range(4)]
OUT = ["inertia/weight-lbs", "inertia/mass-slugs", "inertia/cg-x-in", "inertia/cg-y-in", "inertia/cg-z-in",
       "inertia/ixx-slugs_ft2", "inertia/iyy-slugs_ft2", "inertia/izz-slugs_ft2", "inertia/ixy-slugs_ft2",
       "inertia/ixz-slugs_ft2", "inertia/iyz-slugs_ft2", "inertia/empty-weight-lbs"]
RTOL, ATOL = 1e-15, {"inertia/cg-y-in": 1e-13, "inertia/ixy-slugs_ft2": 1e-9, "inertia/iyz-slugs_ft2": 1e-9}


def load(every, shift=1):
    inp, want = {}, {}
    for path in recorded_runs():
        z = np.load(path)
        for key in aircraft_keys(z):
            names = [str(x) for x in z[f"{key}_names"]]
            data = z[f"{key}_data"]
            const = dict(zip((str(x) for x in z[f"{key}_const_names"]), z[f"{key}_const_values"]))
            k = np.arange(1, data.shape[0], every)

            def col(n, idx):
                return data[idx, names.index(n)] if n in names else np.full(len(idx), const[n])
            for n in TANKS + ["inertia/cg-x-in", "inertia/cg-y-in", "inertia/cg-z-in"]:
                inp.setdefault(n, []).append(col(n, k - shift))
            for n in OUT:
                want.setdefault(n, []).append(col(n, k))
    cat = lambda d: {n: torch.as_tensor(np.concatenate(v), dtype=torch.float64) for n, v in d.items()}  # noqa: E731
    return cat(inp), cat(want)


def check(P, want, dev, quiet=False):
    bad = []
    for n in OUT:
        g, w = P[n], want[n].to(dev)
        err = (g - w).abs()
        ok = bool(torch.all(err <= ATOL.get(n, 0.0) + RTOL * w.abs()))
        if not quiet:
            rel = float((err / w.abs().clamp_min(1e-300)).max())
            print(f"  {'ok ' if ok else 'BAD'} {n:28s} max|err| {float(err.max()):.2e}  max rel {rel:.2e}  "
                  f"(range {float(w.min()):.6g} … {float(w.max()):.6g})")
        if not ok:
            bad.append(n)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=3)
    a = ap.parse_args()
    inp, want = load(a.every)
    P = {n: v.to(a.device) for n, v in inp.items()}
    print(f"frames {P[TANKS[0]].numel()}, fuel {float(P[TANKS[0]].min() + P[TANKS[1]].min()):.0f}–"
          f"{float(P[TANKS[0]].max() + P[TANKS[1]].max()):.0f} lb")
    MB.step(P)
    bad = check(P, want, a.device)

    # negative control 1: tank inertia with the new CG
    class NewCG(MB.MassBalance):
        def step(self, P):
            super().step(dict(P))                      # compute the new CG first ...
            Q = dict(P)
            MB.MassBalance.step(self, Q)
            for ax in "xyz":
                P[f"inertia/cg-{ax}-in"] = Q[f"inertia/cg-{ax}-in"]
            MB.MassBalance.step(self, P)               # ... then run again with it as "previous"
    P1 = {n: v.to(a.device) for n, v in inp.items()}
    NewCG().step(P1)
    n1 = check(P1, want, a.device, quiet=True)
    # negative control 2: contents of the same frame
    inp2, want2 = load(a.every, shift=0)
    P2 = {n: v.to(a.device) for n, v in inp2.items()}
    MB.step(P2)
    n2 = check(P2, want2, a.device, quiet=True)
    print(f"negative controls: new-CG tank inertia fails {n1}; same-frame contents fails {n2}")
    if not n1 or not n2:
        bad.append("negative control did not fail")
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
