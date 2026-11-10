"""reset(ic, gear_up=True) vs golden/driver.py Aircraft.reset(gear_up=True): landing gear retracted after RunIC.

    python tests/test_gear_up.py [--n 12] [--frames 300]       # CPU, glibc transcendentals: bit for bit

JSBSim loads the F-16 with the gear down; an air start wants it up (CDgear alone is about as much drag as the rest of
the airframe at cruise). The golden set is recorded gear down, so this test makes its own truth: each IC is reset in
CPU JSBSim through golden/driver.py with gear_up=True and flown with random in-range commands (changed every 0.5 s);
the batched reset + frame must match every channel the models write, every frame.
Negative control: the same comparison with gear_up=False on the batched side must fail.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "golden"))


N_NAMES = [0]


def run(ics, frames, gear_up_batched):
    import driver as D
    from gpufdm.reset import FDM
    rng = np.random.default_rng(3)
    cmds = np.zeros((frames, len(ics), 4))
    for k in range(0, frames, 30):
        c = np.stack([rng.uniform(-1, 1, len(ics)), rng.uniform(-1, 1, len(ics)), rng.uniform(-1, 1, len(ics)),
                      rng.uniform(0, 1, len(ics))], 1)
        cmds[k:k + 30] = c
    cpu = []
    for ic in ics:
        a = D.Aircraft()
        a.reset(*ic, gear_up=True)
        cpu.append(a)
    sim = FDM("cpu")
    sim.reset(torch.tensor(ics, dtype=torch.float64), gear_up=gear_up_batched)
    catalog = {ln.split(" ")[0] for ln in cpu[0].fdm.query_property_catalog("").splitlines()}
    names = sorted(n for n in sim.P if n in catalog and n not in sim.unmodeled)
    N_NAMES[0] = len(names)
    for k in range(frames + 1):
        for n in names:
            g = sim.P[n]
            w = torch.tensor([a.fdm[n] for a in cpu], dtype=torch.float64)
            bad = ~((g == w) | (torch.isnan(g) & torch.isnan(w)))
            if bool(bad.any()):
                return f"frame {k}: {n} differs in {int(bad.sum())} / {len(ics)} (max |err| {float((g - w).abs().max()):.3e})"
        if k == frames:
            return None
        for i, a in enumerate(cpu):
            a.command(cmds[k, i])
            a.step()
        sim.step(torch.tensor(cmds[k], dtype=torch.float64))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--frames", type=int, default=300)
    a = ap.parse_args()
    import libm_glibc
    libm_glibc.patch_torch()
    rng = np.random.default_rng(11)
    ics = [(rng.uniform(-60, 60), rng.uniform(-180, 180), rng.uniform(5000, 30000), rng.uniform(0, 360),
            rng.uniform(250, 500)) for _ in range(a.n)]
    bad = run(ics, a.frames, True)
    print(f"{a.n} ICs, {a.frames} frames, {N_NAMES[0]} channels, gear up on both sides: {'identical' if bad is None else bad}")
    neg = run(ics, 5, False)
    print(f"negative control (batched side gear down): {'not caught' if neg is None else 'caught: ' + neg}")
    ok = bad is None and neg is not None
    print("ALL PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
