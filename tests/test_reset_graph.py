"""reset.GraphedFDM (reset + CUDA graph) and masked resets, bit for bit against the eager reset.FDM.

    python tests/test_reset_graph.py [--frames 240]

Batch: the first aircraft of every recorded run (golden ICs and commands), CUDA.
  1. GraphedFDM: reset(ic), then step → every property identical to eager reset.FDM, every frame.
  2. At frame k, reset(ic2, mask) on half of the batch (ic2 = the ICs rolled by one, so each row gets a different
     IC) in both the graphed and the eager simulator, then step on: masked rows must equal a fresh eager
     reset.FDM(ic2[mask]) stepped with the same commands; unmasked rows must equal the run that was never reset.
     Also a masked reset issued before the graph is captured (eager path inside GraphedFDM).
Negative control: skipping the module-state scatter (PID history, engine) must break (2).
Result (0925): all identical.
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "golden"))
import replay_fdm as R  # noqa: E402
from gpufdm import reset as RS  # noqa: E402


def same(PA, PB, rows_a=None, rows_b=None, skip=()):
    bad = []
    for k in PA:
        if k in skip or k not in PB:
            continue
        a, b = PA[k], PB[k]
        if rows_a is not None:
            a = a[rows_a]
        if rows_b is not None:
            b = b[rows_b]
        eq = (a == b) | (torch.isnan(a) & torch.isnan(b))
        if not bool(eq.all()):
            bad.append(k)
    return bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=240)
    a = ap.parse_args()
    dev = "cuda"
    seqs = [s for s in R.load_sequences("*") if s["key"] == "ac0"]
    n = len(seqs)
    ic = torch.tensor(np.array([s["ic"] for s in seqs]), dtype=torch.float64, device=dev)
    T = a.frames
    cmd = torch.stack([torch.as_tensor(s["cmd"][:T] if len(s["cmd"]) >= T else
                                       torch.cat([torch.as_tensor(s["cmd"]),
                                                  torch.as_tensor(s["cmd"][-1:]).repeat(T - len(s["cmd"]), 1)]))
                       for s in seqs], 1).to(dev, torch.float64)                       # [T, n, 4]
    k = T // 2
    mask = torch.arange(n, device=dev) % 2 == 0
    ic2 = ic.roll(1, 0)
    print(f"batch {n}, {T} frames, masked reset of {int(mask.sum())} rows at frame {k}")
    bad = []

    E = RS.FDM(dev)
    E.reset(ic)
    G = RS.GraphedFDM(dev)
    G.reset(ic)
    skip = set(E.unmodeled)
    for t in range(k):
        E.step(cmd[t])
        G.step(cmd[t])
        b = same(E.P, G.P, skip=skip)
        if b:
            bad.append(f"graphed != eager at frame {t + 1}: {b[:5]}")
            break
    print("1. graphed vs eager, full reset:", "identical" if not bad else bad[-1])

    # never-reset reference, fresh reference for the masked rows
    N = RS.FDM(dev)
    N.reset(ic)
    for t in range(k):
        N.step(cmd[t])
    Fr = RS.FDM(dev)
    Fr.reset(ic2[mask])
    E.reset(ic2, mask)
    G.reset(ic2, mask)
    for sim, name in ((E, "eager"), (G, "graphed")):
        b = same(sim.P, Fr.P, rows_a=mask, skip=skip)
        if b:
            bad.append(f"{name} masked rows after reset != fresh reset: {b[:5]}")
    for t in range(k, T):
        E.step(cmd[t])
        G.step(cmd[t])
        N.step(cmd[t])
        Fr.step(cmd[t][mask])
    for sim, name in ((E, "eager"), (G, "graphed")):
        b1 = same(sim.P, Fr.P, rows_a=mask, skip=skip)
        b2 = same(sim.P, N.P, rows_a=~mask, rows_b=~mask, skip=skip)
        print(f"2. {name}: masked rows vs fresh {'identical' if not b1 else b1[:5]}; "
              f"other rows vs never-reset {'identical' if not b2 else b2[:5]}")
        if b1 or b2:
            bad.append(f"{name} after masked reset")

    # masked reset before the graph exists (eager path inside GraphedFDM)
    G2 = RS.GraphedFDM(dev)
    G2.reset(ic)
    G2.reset(ic2, mask)
    E2 = RS.FDM(dev)
    E2.reset(ic)
    E2.reset(ic2, mask)
    for t in range(20):
        G2.step(cmd[t])
        E2.step(cmd[t])
    b = same(E2.P, G2.P, skip=skip)
    print("3. masked reset before capture:", "identical" if not b else b[:5])
    if b:
        bad.append("masked reset before capture")

    # negative control: no module-state scatter
    class NoState(RS.FDM):
        def _state_refs(self):
            return []
    X = NoState(dev)
    X.reset(ic)
    for t in range(k):
        X.step(cmd[t])
    X.reset(ic2, mask)
    for t in range(k, T):
        X.step(cmd[t])
    nb = same(X.P, Fr.P, rows_a=mask, skip=skip)
    print(f"negative control (no module-state scatter): {len(nb)} properties differ")
    if not nb:
        bad.append("negative control did not fail")
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
