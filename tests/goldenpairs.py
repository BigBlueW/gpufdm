"""Shared by the module tests: golden channels at frame k and at earlier frames, flattened over runs and aircraft.

    cols = load_lagged({0: [...names at k], 1: [...at k−1], 2: [...], 3: [...]}, every=5, kmin=4)
    cols[(lag, name)] -> float64 tensor [N]
Extra golden arrays are available as names "Tl2b[i,j]", "Tec2b[i,j]", "Faero[i]", "Maero[i]".
"""
import fnmatch
import json
import os
import re

import numpy as np
import torch

from gpufdm.golden_io import DATA

EXTRA = {"Tl2b": (3, 3), "Tec2b": (3, 3), "Faero": (3,), "Maero": (3,)}


def recorded_runs(pattern="*"):
    """Paths of the recorded FDM runs (golden/data/manifest.json); other npz in data/ are referee, obs, ... goldens."""
    man = json.load(open(os.path.join(DATA, "manifest.json")))["runs"]
    return [os.path.join(DATA, r["file"]) for r in man if fnmatch.fnmatch(r["file"], pattern + ".npz")]


def aircraft_keys(z):
    return sorted({k.split("_")[0] for k in z.files if re.match(r"ac\d+_", k)})


def load_lagged(want, every=5, kmin=1, pattern="*"):
    out = {}
    for path in recorded_runs(pattern):
        z = np.load(path)
        for key in aircraft_keys(z):
            names = [str(x) for x in z[f"{key}_names"]]
            data = z[f"{key}_data"]
            const = dict(zip((str(x) for x in z[f"{key}_const_names"]), z[f"{key}_const_values"]))
            T = data.shape[0]
            k = np.arange(kmin, T, every)

            def col(n, idx):
                if n.split("[")[0] in EXTRA:
                    base, ij = n.split("[")
                    ij = tuple(int(x) for x in ij.rstrip("]").split(","))
                    return z[f"{key}_{base}"][(idx,) + ij]
                return data[idx, names.index(n)] if n in names else np.full(len(idx), const[n])
            for lag, ns in want.items():
                for n in ns:
                    out.setdefault((lag, n), []).append(col(n, k - lag))
    return {k: torch.as_tensor(np.concatenate(v), dtype=torch.float64) for k, v in out.items()}


def compare(P, want, names, rtol, atol=None, dev="cpu", periodic=None, quiet=False):
    """print per-channel max abs/rel error; return list of failing names."""
    atol = atol or {}
    periodic = periodic or {}
    bad = []
    for n in names:
        g, w = P[n], want[n].to(dev)
        d = g - w
        per = next((v for k, v in periodic.items() if n.startswith(k)), None)
        if per:
            d = (d + per / 2) % per - per / 2
        err = d.abs()
        a = next((v for k, v in atol.items() if n.startswith(k)), 0.0)
        ok = bool(torch.all(err <= a + rtol * w.abs()))
        if not quiet:
            rel = float((err / w.abs().clamp_min(1e-300)).max())
            i = int(torch.argmax(err))
            print(f"  {'ok ' if ok else 'BAD'} {n:36s} max|err| {float(err.max()):.2e}  max rel {rel:.2e}"
                  + ("" if ok else f"   worst: got {float(g[i]):.17g} want {float(w[i]):.17g}"))
        if not ok:
            bad.append(n)
    return bad
