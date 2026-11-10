"""GraphedFDM (one CUDA graph per frame) must give exactly the same frames as the eager FDM.

    python tests/test_graph.py [--frames 300]
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

from gpufdm.fdm import FDM, GraphedFDM  # noqa: E402
from test_closed_loop import load  # noqa: E402

WATCH = ["position/h-sl-ft", "velocities/vt-fps", "attitude/phi-rad", "attitude/theta-rad", "attitude/psi-rad",
         "fcs/elevator-pos-rad", "propulsion/total-fuel-lbs", "propulsion/engine/thrust-lbs", "aero/alpha-rad"]


def main():
    T = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 300
    G, C, TEC = load(T)
    dev = "cuda"
    G = {k: torch.as_tensor(v, dtype=torch.float64, device=dev) for k, v in G.items()}
    C = torch.as_tensor(C, dtype=torch.float64, device=dev)
    TEC = torch.as_tensor(TEC, dtype=torch.float64, device=dev)
    a, b = FDM(dev), GraphedFDM(dev)
    a.seed_from_golden(G, 3, Tec2b=TEC)
    b.seed_from_golden(G, 3, Tec2b=TEC)
    b.capture(C[3])
    worst = 0.0
    for k in range(3, T):
        pa, pb = a.step(C[k]), b.step(C[k])
        for n in WATCH:
            worst = max(worst, float((pa[n] - pb[n]).abs().max()))
    print(f"{C.shape[1]} runs × {T - 3} frames: max |eager − graphed| over {len(WATCH)} channels = {worst:.3e}")
    assert worst == 0.0
    print("ok")


if __name__ == "__main__":
    main()
