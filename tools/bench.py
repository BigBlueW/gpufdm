"""Throughput of the batched frame: aircraft-frames per second at several batch sizes.

    python tools/bench.py [--sizes 256,1024,4096,16384] [--frames 200] [--graph]

Seeds every aircraft from golden runs (tiled to the batch size) and steps with each run's own commands.
For reference, CPU JSBSim is about 880 aircraft-frames/s per process (golden/replay_fdm.py measured).
"""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "tests"))

from gpufdm.fdm import FDM, GraphedFDM  # noqa: E402
from test_closed_loop import load  # noqa: E402


def main():
    sizes = [int(x) for x in (sys.argv[sys.argv.index("--sizes") + 1] if "--sizes" in sys.argv else "256,1024,4096,16384").split(",")]
    F = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 200
    G, C, TEC = load(F + 4)
    R = C.shape[1]
    dev = "cuda"
    for n in sizes:
        idx = torch.arange(n) % R
        ii = idx.numpy()
        g = {k: torch.as_tensor(v[:4][:, ii], dtype=torch.float64, device=dev) for k, v in G.items()}   # seed: frames 0..3
        c = torch.as_tensor(C[:, ii], dtype=torch.float64, device=dev)
        tec = torch.as_tensor(TEC[:4][:, ii], dtype=torch.float64, device=dev)
        graph = "--graph" in sys.argv
        sim = GraphedFDM(dev) if graph else FDM(dev)
        sim.seed_from_golden(g, 3, Tec2b=tec)
        if graph:
            sim.capture(c[3])
        for k in range(3, 13):                  # warm-up
            sim.step(c[k])
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for k in range(13, F):
            sim.step(c[k])
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        frames = (F - 13) * n
        print(f"batch {n:6d}: {frames / dt:12,.0f} aircraft-frames/s  ({dt / (F - 13) * 1e3:.1f} ms per frame)"
              f"  = {frames / dt / 880:.0f}× one CPU JSBSim process", flush=True)
        del sim, g, c, tec
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
