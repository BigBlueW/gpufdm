"""gpufdm vs real JSBSim 1.3.1 for any aircraft: same reset, same commands, every property every frame.

    python tools/vs_jsbsim.py f15                         # CPU, glibc transcendentals: bit for bit
    python tools/vs_jsbsim.py T38 --n 6 --frames 600 --alt 5000:25000 --vc 200:400 --gear-up
    python tools/vs_jsbsim.py c172p --libm                # torch's own libm: report errors instead of bits

Each IC is reset in CPU JSBSim through golden/driver.py (load, IC, RunIC, [gear up], starter frame, set-running)
and flown with random in-range commands (aileron, elevator, rudder, throttle to every engine), changed every
--hold frames; gpufdm.reset.FDM runs all ICs as one batch. Compared: every property in JSBSim's catalog that gpufdm
writes. The run stops at the first difference and names the frame, the property and how many ICs differ; the
model execution order (Propagate ... Accelerations) makes the first differing property point at the module.

Also reported: properties JSBSim changes during the run that gpufdm does not write at all (not modelled), so
"identical" never hides a missing output.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "golden"))


def _range(s):
    a, b = s.split(":")
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("aircraft")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--hold", type=int, default=30, help="frames between command changes")
    ap.add_argument("--alt", type=_range, default=(5000.0, 25000.0))
    ap.add_argument("--vc", type=_range, default=(200.0, 400.0), help="calibrated airspeed range, kts")
    ap.add_argument("--amp", type=float, default=1.0, help="command amplitude (aileron, elevator, rudder)")
    ap.add_argument("--gear-up", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--libm", action="store_true", help="torch's own libm (no glibc patch): report relative errors")
    ap.add_argument("--keep-going", action="store_true", help="do not stop at the first difference")
    a = ap.parse_args()
    if not a.libm:
        import libm_glibc
        libm_glibc.patch_torch()
    import driver as D
    from gpufdm.reset import FDM

    rng = np.random.default_rng(a.seed)
    ics = [(rng.uniform(-60, 60), rng.uniform(-180, 180), rng.uniform(*a.alt), rng.uniform(0, 360), rng.uniform(*a.vc))
           for _ in range(a.n)]
    cmds = np.zeros((a.frames, a.n, 4))
    for k in range(0, a.frames, a.hold):
        cmds[k:k + a.hold] = np.stack([a.amp * rng.uniform(-1, 1, a.n), a.amp * rng.uniform(-1, 1, a.n),
                                       a.amp * rng.uniform(-1, 1, a.n), rng.uniform(0, 1, a.n)], 1)
    cpu = []
    for ic in ics:
        ac = D.Aircraft(aircraft=a.aircraft)
        ac.reset(*ic, gear_up=a.gear_up)
        cpu.append(ac)
    sim = FDM("cpu", aircraft=a.aircraft)
    sim.reset(torch.tensor(ics, dtype=torch.float64), gear_up=a.gear_up)
    catalog = {ln.split(" ")[0] for ln in cpu[0].fdm.query_property_catalog("").splitlines() if ln.strip()}
    from gpufdm.props import canon
    catalog = {canon(n): n for n in catalog}
    names = sorted(n for n in sim.P if n in catalog and n not in sim.unmodeled)
    others = sorted(n for n in catalog if n not in names)
    first = {n: np.array([ac.fdm[catalog[n]] for ac in cpu]) for n in others}
    changed = set()
    worst = {}
    bad = None
    for k in range(a.frames + 1):
        for n in others:
            if n not in changed:
                v = np.array([ac.fdm[catalog[n]] for ac in cpu])
                if not np.array_equal(v, first[n], equal_nan=True):
                    changed.add(n)
        for n in names:
            g = sim.P[n].to(torch.float64)
            w = torch.tensor([ac.fdm[catalog[n]] for ac in cpu], dtype=torch.float64)
            same = (g == w) | (torch.isnan(g) & torch.isnan(w))
            if a.libm:
                rel = float(((g - w).abs() / w.abs().clamp_min(1e-12)).nan_to_num(0.0).max())
                if rel > worst.get(n, (0.0, 0))[0]:
                    worst[n] = (rel, k)
            elif not bool(same.all()) and bad is None:
                j = int(torch.nonzero(~same)[0])
                bad = (f"frame {k}: {n} differs in {int((~same).sum())} / {a.n} ICs "
                       f"(e.g. IC {j}: JSBSim {float(w[j])!r}, gpufdm {float(g[j])!r})")
                if not a.keep_going:
                    break
        if (bad is not None and not a.keep_going) or k == a.frames:
            break
        for i, ac in enumerate(cpu):
            ac.command(cmds[k, i])
            ac.step()
        sim.step(torch.tensor(cmds[k], dtype=torch.float64))
    print(f"{a.aircraft}: {a.n} ICs, {k} frames compared, {len(names)} properties gpufdm writes")
    if a.libm:
        top = sorted(worst.items(), key=lambda kv: -kv[1][0])[:15]
        print("  largest relative errors:")
        for n, (e, kk) in top:
            print(f"    {e:.2e}  {n}  (frame {kk})")
    else:
        print("  " + ("identical" if bad is None else "FIRST DIFFERENCE " + bad))
    unmod = sorted(changed)
    print(f"  not modelled but changing in JSBSim: {len(unmod)}" + (f": {unmod}" if unmod else ""))
    sys.exit(0 if (bad is None and not unmod) else 1)


if __name__ == "__main__":
    main()
