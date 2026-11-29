"""Throughput from a batched reset (no golden data needed): aircraft-frames per second at several batch sizes.

    python tools/bench_reset.py [--sizes 4096,16384] [--frames 300] [--graph] [--aircraft f16]

Every aircraft is reset from a random IC (5 000–30 000 ft, 250–450 kt) with gpufdm.reset.FDM (or GraphedFDM) and
stepped with random commands that change every 30 frames. Works with the F-16-only version too (no --aircraft).
"""
import argparse
import inspect
import os
import sys
import time

import torch

sys.path.insert(0, os.getcwd())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default="4096,16384")
    ap.add_argument("--frames", type=int, default=300)
    ap.add_argument("--graph", action="store_true")
    ap.add_argument("--aircraft", default=None)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--diagnostics", action="store_true",
                    help="also compute the properties nothing else reads (the multi-aircraft version; off by default here)")
    a = ap.parse_args()
    from gpufdm.reset import FDM, GraphedFDM
    dev = "cuda"
    g = torch.Generator().manual_seed(1)
    for n in [int(x) for x in a.sizes.split(",")]:
        ic = torch.stack([torch.rand(n, generator=g) * 120 - 60, torch.rand(n, generator=g) * 360 - 180,
                          5000 + 25000 * torch.rand(n, generator=g), 360 * torch.rand(n, generator=g),
                          250 + 200 * torch.rand(n, generator=g)], 1).double().to(dev)
        cmds = [torch.cat([2 * torch.rand(n, 3, generator=g) - 1, torch.rand(n, 1, generator=g)], 1).double().to(dev)
                for _ in range(a.frames // 30 + 1)]
        cls = GraphedFDM if a.graph else FDM
        kw = {"aircraft": a.aircraft} if a.aircraft else {}
        if "diagnostics" in inspect.signature(cls.__init__).parameters:
            kw["diagnostics"] = a.diagnostics
        if "n" in inspect.signature(cls.__init__).parameters:
            kw["n"] = n
        sim = cls(dev, **kw)
        sim.reset(ic)
        for k in range(10):                          # warm-up (and capture)
            sim.step(cmds[0])
        torch.cuda.synchronize()
        best = None
        for _ in range(a.repeat):
            t0 = time.perf_counter()
            for k in range(a.frames):
                sim.step(cmds[k // 30])
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            best = dt if best is None else min(best, dt)
        h = sim.P["position/h-sl-ft"]
        print(f"batch {n:6d} {'graph' if a.graph else 'eager'}: {a.frames * n / best:12,.0f} aircraft-frames/s "
              f"({best / a.frames * 1e3:.2f} ms/frame)  finite h: {int(torch.isfinite(h).sum())}/{n}", flush=True)
        del sim
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
