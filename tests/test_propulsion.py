"""Propulsion (FGTurbine + tanks + direct thruster) vs golden, stepped frame by frame.

    python tests/test_propulsion.py [--cuda] [--frames 3600]

Propulsion runs after Atmosphere, FCS, MassBalance and Auxiliary in the same frame, so every input
(throttle position, Mach, density altitude, qbar, T, rho, CG) is taken from the same golden frame k.
Engine and tank state start from golden frame 0 (after golden/driver.py's reset: engine set running, 2 × 1500 lb).
propulsion/refuel as the manifest records it: on from the start (refuel_*) or switched on before the step that
leaves frame refuel_on_frame (burn_then_refuel; past the default 3600 frames).
"""
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

from gpufdm.golden_io import DATA  # noqa: E402
from gpufdm.model import engine_root, f16_root  # noqa: E402
from gpufdm.propulsion import Propulsion  # noqa: E402
from test_fcs import load_sequences  # noqa: E402

CHECK = ["propulsion/engine/n1", "propulsion/engine/n2", "propulsion/engine/thrust-lbs",
         "propulsion/engine/fuel-flow-rate-pps", "propulsion/tank/contents-lbs", "propulsion/tank[1]/contents-lbs",
         "propulsion/total-fuel-lbs"]
MOM = {}
CHECK += ["forces/fbx-prop-lbs", "moments/l-prop-lbsft", "moments/m-prop-lbsft", "moments/n-prop-lbsft"]


def main():
    dev = "cuda" if "--cuda" in sys.argv and torch.cuda.is_available() else "cpu"
    T = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 3600
    G, R, files = load_sequences(T, with_files=True)
    G = {k: torch.as_tensor(v, dtype=torch.float64, device=dev) for k, v in G.items()}
    man = {r["file"]: r for r in json.load(open(os.path.join(DATA, "manifest.json")))["runs"]}
    prop = Propulsion(f16_root(), engine_root(), device=dev)
    P = {k: v[0].clone() for k, v in G.items()}
    prop.reset_from(P)
    prop.refuel = torch.tensor([bool(man.get(f, {}).get("refuel")) for f in files], device=dev)
    on = {}
    for j, f in enumerate(files):
        k = man.get(f, {}).get("refuel_on_frame")
        if k is not None:
            on.setdefault(int(k) + 1, []).append(j)
    print(f"refuel from the start: {int(prop.refuel.sum())} sequences; switched on later: {on}")
    checks = [c for c in CHECK if c in G] + [k for k, g in MOM.items() if g in G]
    print(f"{R} runs × {T} frames on {dev}; checking {checks}")
    worst = {c: (0.0, -1) for c in checks}
    for k in range(1, T):
        for j in on.get(k, []):
            prop.refuel[j] = True
        for n, v in G.items():
            P[n] = v[k]
        prop.step(P, 1.0 / 60)
        for c in checks:
            g = G[MOM.get(c, c)][k]
            e = float((P[c] - g).abs().max() / max(float(g.abs().max()), 1e-6))
            if e > worst[c][0]:
                worst[c] = (e, k)
    for c, (e, k) in sorted(worst.items(), key=lambda kv: -kv[1][0]):
        print(f"  {e:.2e}  {c}  (worst at frame {k})")
    fuel_end = float(G["propulsion/total-fuel-lbs"][T - 1].min())
    print(f"  lowest remaining fuel in the golden at frame {T - 1}: {fuel_end:.1f} lb")
    assert max(e for e, _ in worst.values()) < 1e-9, worst
    print("ok")


if __name__ == "__main__":
    main()
