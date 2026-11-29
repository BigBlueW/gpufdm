"""Closed loop: seed every golden run at frame k0, replay its commands through the assembled GPU frame, and
report how each state channel drifts from the golden over time.

    python tests/test_closed_loop.py [--cuda] [--frames 600] [--k0 3]

A golden-seeded run starts ~1e-12 off (the ECI quaternion is rebuilt from matrices), so this checks that the
assembly is right, not bit-exactness: errors must stay tiny for seconds, not explode within a few frames.
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gpufdm.fdm import FDM  # noqa: E402
from gpufdm.golden_io import DATA, runs  # noqa: E402

WATCH = ["position/h-sl-ft", "position/lat-gc-deg", "position/long-gc-deg", "velocities/vt-fps",
         "attitude/phi-rad", "attitude/theta-rad", "attitude/psi-rad", "velocities/p-rad_sec", "velocities/q-rad_sec",
         "aero/alpha-rad", "propulsion/total-fuel-lbs", "fcs/elevator-pos-rad", "propulsion/engine/thrust-lbs"]


def load(T):
    import json
    man = {r["file"]: r for r in json.load(open(os.path.join(DATA, "manifest.json")))["runs"]}
    seqs, cmds, tec, names, refuel = [], [], [], None, []
    for p in runs():
        z = np.load(p, allow_pickle=False)
        for a in ("ac0", "ac1"):
            if f"{a}_names" not in z.files or z[f"{a}_data"].shape[0] < T + 1:
                continue
            d = dict(zip([str(x) for x in z[f"{a}_names"]], z[f"{a}_data"][:T + 1].T))
            for n, v in zip(z[f"{a}_const_names"], z[f"{a}_const_values"]):
                d[str(n)] = np.full(T + 1, v)
            seqs.append(d)
            cmds.append(z[f"{a}_cmd"][:T])
            tec.append(z[f"{a}_Tec2b"][:T + 1])
            r = man.get(os.path.basename(p), {})
            assert r.get("refuel_on_frame") is None or r["refuel_on_frame"] >= T, "refuel switched on inside the window"
            refuel.append(bool(r.get("refuel")))
            names = set(d) if names is None else names & set(d)
    G = {n: np.stack([s[n] for s in seqs], 1) for n in sorted(names)}
    return G, np.stack(cmds, 1), np.stack(tec, 1), refuel  # [T+1, R], [T, R, 4], [T+1, R, 3, 3], [R]


def main():
    dev = "cuda" if "--cuda" in sys.argv and torch.cuda.is_available() else "cpu"
    T = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 600
    k0 = int(sys.argv[sys.argv.index("--k0") + 1]) if "--k0" in sys.argv else 3
    G, C, TEC, refuel = load(T)
    G = {k: torch.as_tensor(v, dtype=torch.float64, device=dev) for k, v in G.items()}
    C = torch.as_tensor(C, dtype=torch.float64, device=dev)
    TEC = torch.as_tensor(TEC, dtype=torch.float64, device=dev)
    R = C.shape[1]
    sim = FDM(dev)
    sim.seed_from_golden(G, k0, Tec2b=TEC)
    sim.prop.refuel = torch.tensor(refuel, device=dev)            # refuel_* runs: propulsion/refuel = 1
    marks = {k0 + 1, k0 + 10, k0 + 60, k0 + 300, T}
    print(f"{R} runs, frames {k0}..{T} on {dev}")
    for k in range(k0, T):
        P = sim.step(C[k])
        if k + 1 in marks:
            t = (k + 1 - k0) / 60.0
            parts = []
            for n in WATCH:
                if n in P and n in G:
                    e = float((P[n] - G[n][k + 1]).abs().max())
                    parts.append(f"{n.split('/')[-1]} {e:.1e}")
            print(f"  +{t:6.2f} s: " + ", ".join(parts))
    e_h = float((sim.P["position/h-sl-ft"] - G["position/h-sl-ft"][T]).abs().max())
    print(f"max altitude error after {(T - k0) / 60:.1f} s: {e_h:.3e} ft")


if __name__ == "__main__":
    main()
