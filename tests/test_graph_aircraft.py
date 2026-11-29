"""GraphedFDM (CUDA graph) vs eager reset.FDM for several aircraft: no golden data needed, CUDA only.

    python tests/test_graph_aircraft.py [--frames 300] [--n 256] [--aircraft f16,f15,737,A4,T38,ball]

Same random ICs and commands; reset, then step. Every property the eager simulator writes must be identical,
bit for bit, every 25 frames (the graph does not change the arithmetic). Halfway through, half of the rows are
reset with the same masked reset in both (the other half keeps flying). diagnostics=False on both
(the property set the graph runs with); the properties diagnostics adds are covered by tools/vs_jsbsim.py.
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))


def make(n, g, dev):
    ic = torch.stack([torch.rand(n, generator=g) * 120 - 60, torch.rand(n, generator=g) * 360 - 180,
                      5000 + 25000 * torch.rand(n, generator=g), 360 * torch.rand(n, generator=g),
                      200 + 150 * torch.rand(n, generator=g)], 1).double().to(dev)
    return ic


def same(a, b):
    return torch.equal(a, b) or bool((torch.isnan(a) & torch.isnan(b)).all() and torch.equal(torch.nan_to_num(a), torch.nan_to_num(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--aircraft", default="f16,f15,737,A4,T38,ball")
    a = ap.parse_args()
    from gpufdm.reset import FDM, GraphedFDM
    dev = "cuda"
    ok = True
    for ac in a.aircraft.split(","):
        g = torch.Generator().manual_seed(3)
        n = a.n
        ic, ic2 = make(n, g, dev), make(n, g, dev)
        cmds = [torch.cat([2 * torch.rand(n, 3, generator=g) - 1, torch.rand(n, 1, generator=g)], 1).double().to(dev)
                for _ in range(a.frames // 30 + 1)]
        eager, graph = FDM(dev, aircraft=ac, diagnostics=False), GraphedFDM(dev, aircraft=ac)
        eager.reset(ic)
        graph.reset(ic)
        bad = None
        half = torch.arange(n, device=dev) % 2 == 0
        for k in range(a.frames):
            if k == a.frames // 2:                                   # masked reset, then compare to a fresh simulator
                eager.reset(ic2, mask=half)
                graph.reset(ic2, mask=half)
            c = cmds[k // 30]
            eager.step(c)
            graph.step(c)
            if k % 25 == 24 or k == a.frames - 1:
                for name, v in eager.P.items():
                    w = graph.P[name]
                    if not same(v, w) and bad is None:
                        bad = f"frame {k}: {name}"
        print(f"{ac:8s} {'identical' if bad is None else 'DIFFERENT ' + bad}")
        ok &= bad is None
    print("ALL PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
