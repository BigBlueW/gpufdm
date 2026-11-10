"""Load golden frames into a batched property dict P (for module-by-module tests)."""
import glob
import json
import os

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(HERE, "golden", "data")


def runs(pattern="*"):
    return sorted(glob.glob(os.path.join(DATA, pattern + ".npz")))


def load_frames(paths=None, every=7, max_frames=None, ac=("ac0", "ac1"), device="cpu"):
    """Sample every `every`-th frame of each run (both aircraft of a duel) → (P, extra).

    P maps property name → float64 tensor [N]; only properties present in every sampled run are kept.
    extra holds the aircraft-level arrays (Faero, Maero, Tl2b, Tec2b) stacked the same way.
    """
    cols, consts, extras = [], [], {"Faero": [], "Maero": [], "Tl2b": [], "Tec2b": []}
    names_common = None
    for p in paths or runs():
        z = np.load(p, allow_pickle=False)
        for a in ac:
            if f"{a}_names" not in z.files:
                continue
            names = [str(x) for x in z[f"{a}_names"]]
            data = z[f"{a}_data"][::every]
            cn = [str(x) for x in z[f"{a}_const_names"]]
            cv = z[f"{a}_const_values"]
            d = dict(zip(names, data.T))
            for n, v in zip(cn, cv):
                d[n] = np.full(data.shape[0], v)
            cols.append(d)
            for k in extras:
                extras[k].append(z[f"{a}_{k}"][::every])
            s = set(d)
            names_common = s if names_common is None else names_common & s
    P = {n: torch.as_tensor(np.concatenate([c[n] for c in cols]), dtype=torch.float64, device=device)
         for n in sorted(names_common)}
    extra = {k: torch.as_tensor(np.concatenate(v), dtype=torch.float64, device=device) for k, v in extras.items()}
    if max_frames:
        P = {k: v[:max_frames] for k, v in P.items()}
        extra = {k: v[:max_frames] for k, v in extra.items()}
    return P, extra
