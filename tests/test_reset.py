"""reset.py (FDM.reset(ic): RunIC + engine start) vs golden frame 0, for every recorded sequence.

    python tests/test_reset.py --glibc          # CPU, glibc transcendentals: every channel the models write, bit for bit
    python tests/test_reset.py --device cuda    # CUDA libm: ~1e-13 relative, and the 250-kt flap knife edge

Frame 0 is the state right after golden/driver.py's reset (two dt = 0 RunIC passes, the starter frame, set-running,
commands). Only the channels some model writes during the reset are compared; the rest (ic/*, the stability/wind-axis
aero extras, distances from start, hook, ...) are listed as unmodeled and printed once.
Result (0925, 81 sequences: grids + duel openings): --glibc 0 differences on all written channels.
CUDA: all within 1e-9 relative (to the value and to the channel's scale) + CUDA_ATOL floors, except the h5000/v250 grid: there the RunIC pass-2 FCS
compares the IC's own vc (250.000000000000 ± 1 ulp) against `vc-kts lt 250` (flaps), so the trailing-edge flap
kinematic starts one 1/120 s step apart; it is reported, not failed.
Negative controls (asserted to fail bit for bit): one RunIC pass instead of two; the AB2 history seeded with pass
2's uvw_i-dot instead of pass 1's.
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "golden"))

KNIFE_EDGE = ("fcs/tef-", "fcs/left-flaperon", "fcs/right-flaperon")      # h5000/v250 only, see above
# CUDA: absolute floors for channels that are ~0 at wings level (lateral terms) and carry pure libm noise there
CUDA_ATOL = {"aero/coefficient/": 1e-11, "accelerations/": 1e-12, "atmosphere/total-wind": 3e-12, "attitude/": 1e-13,
             "fcs/": 1e-14}
PENDING = {}


def diffs(sim, P0, names):
    out = {}
    for n in names:
        w = P0[n]
        ok = ~torch.isnan(w)
        g = sim.P[n].to(torch.float64)
        d = (g - w).abs()
        out[n] = (d, ok, w)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--glibc", action="store_true")
    ap.add_argument("--runs", default="*")
    a = ap.parse_args()
    if a.glibc:
        import libm_glibc
        libm_glibc.patch_torch()
        a.device = "cpu"
    import replay_fdm as R
    from gpufdm import fdm as F
    from gpufdm.reset import FDM

    seqs = R.load_sequences(a.runs)
    P0 = R.frame0(seqs, a.device)
    ic = torch.stack([P0[f"_ic[{i}]"] for i in range(5)], 1)
    refuel = torch.tensor([s["refuel"] for s in seqs], device=a.device)     # refuel_*: propulsion/refuel = 1
    sim = FDM(a.device)
    sim.reset(ic, refuel=refuel)
    both = sorted(n for n in P0 if n in sim.P and not n.startswith("_ic"))
    names = [n for n in both if n not in sim.unmodeled]
    D = diffs(sim, P0, both)
    stale = [n for n in both if n in sim.unmodeled and bool((D[n][1] & (D[n][0] > 0)).any())]
    print(f"{len(seqs)} sequences; {len(names)} written channels compared; {len(both) - len(names)} never written "
          f"(post-load value), of which {len(stale)} differ from golden (not modeled): {stale}")
    for n, why in PENDING.items():
        print(f"  pending: {n} ({why})")
    D = {n: D[n] for n in names if n not in PENDING}
    bad = []
    edge = torch.zeros(len(seqs), dtype=torch.bool, device=a.device)
    for n, (d, ok, w) in D.items():
        if a.glibc:
            fail = ok & (d > 0)
        else:
            scale = w[ok].abs().max() if bool(ok.any()) else 0.0
            floor = next((v for k, v in CUDA_ATOL.items() if n.startswith(k)), 1e-15)
            fail = ok & (d > 1e-9 * w.abs() + 1e-9 * scale + floor)
            if n.startswith(KNIFE_EDGE):
                edge |= fail
                continue
        if bool(fail.any()):
            i = int(torch.argmax(torch.where(ok, d, torch.zeros_like(d))))
            print(f"  BAD {n:40s} in {int(fail.sum()):3d} seqs, max |err| {float(d[ok].max()):.3e}   e.g. {seqs[i]['tag']}")
            bad.append(n)
    if not a.glibc:
        tags = sorted({seqs[j]["tag"].split("__")[-1] for j in torch.nonzero(edge).flatten().tolist()})
        print(f"  flap knife edge (reported, not failed) in {int(edge.sum())} sequences: {tags}")
        if any(t != "h5000_v250" for t in tags):
            bad.append("flap difference outside the 250-kt knife edge")
    exact = sum(1 for n, (d, ok, w) in D.items() if not bool((ok & (d > 0)).any()))
    print(f"bit-exact channels: {exact} / {len(D)}")

    # negative controls: must break exactness (and, on CUDA, the tolerance) somewhere
    class OnePass(FDM):
        def _run(self, P, dt, integrate):
            if dt == 0.0 and getattr(self, "_skip", False):
                return
            super()._run(P, dt, integrate)
            if dt == 0.0:
                self._skip = True

    class WrongHistory(FDM):
        def _run(self, P, dt, integrate):
            if dt != 0.0:
                for i in range(3):
                    P[f"_prop/acc_h1[{i}]"] = P[F.UVWIDOT[i]].clone()
            super()._run(P, dt, integrate)

    for cls in (OnePass, WrongHistory):
        s = cls(a.device)
        s.reset(ic, refuel=refuel)
        n_bad = sum(1 for n in D if bool((~torch.isnan(P0[n]) & ((s.P[n] - P0[n]).abs() > 1e-9 * P0[n].abs() + 1e-12)).any()))
        print(f"negative control {cls.__name__}: {n_bad} channels off")
        if n_bad == 0:
            bad.append(f"negative control {cls.__name__} did not fail")
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
