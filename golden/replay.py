"""Replay a golden run's command sequence open-loop through CPU JSBSim and write a candidate npz in the golden format.

    OMP_NUM_THREADS=1 python golden/replay.py golden/data/RUN.npz \
        --out /tmp/cand.npz [--perturb refuel|dt|none]

Two uses:
1. Self-test of the golden pipeline: an unperturbed replay must match the golden bit for bit (compare.py → all zero),
   i.e. the golden is reproducible from (IC, cmd) alone — exactly what the GPU port gets as input.
2. Negative control: --perturb refuel (Host vs flight-test fuel) or dt (1/60 → 1/59.9) must be caught by compare.py.
It is also the reference for how a candidate should be written (only the acN_names / acN_data keys are required).
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import driver as D  # noqa: E402
import record as R  # noqa: E402


def replay(golden, perturb="none"):
    g = np.load(golden)
    meta = json.loads(str(g["meta"]))
    out = {}
    on = meta.get("refuel_on_frame")
    for i in range(meta["n_aircraft"]):
        key = f"ac{i}"
        ac = D.Aircraft(dt=1.0 / 59.9 if perturb == "dt" else D.DT)
        ic = g[f"{key}_ic"]
        ac.reset(*ic, refuel=bool(meta.get("refuel")) or perturb == "refuel")
        rec = R.Recorder(ac.fdm)
        rec.snap()
        cmds = []
        for k, c in enumerate(g[f"{key}_cmd"]):
            ac.command(c)
            cmds.append(R.applied_cmd(ac.fdm))
            if k == on:
                ac.fdm["propulsion/refuel"] = 1          # as golden/record.py: before step k
            ac.step()
            rec.snap()
        out.update(rec.arrays(key, cmds, ic))
    return out, dict(meta, replay_of=os.path.basename(golden), perturb=perturb)


def _verify_one(path):
    arr, _ = replay(path)
    g = np.load(path)
    import compare as C
    worst = []
    for key in sorted({k.split("_")[0] for k in arr}):
        gc, cc = C.channels(g, key), C.channels(arr, key)
        if set(gc) != set(cc):
            worst.append((key, "channel sets differ", len(set(gc) ^ set(cc))))
        for n in set(gc) & set(cc):
            a, b = np.broadcast_arrays(np.asarray(gc[n]), np.asarray(cc[n]))
            if a.shape != b.shape or not np.array_equal(a, b, equal_nan=True):
                worst.append((key, n, float(np.nanmax(np.abs(a - b))) if a.shape == b.shape else "shape"))
        if not np.array_equal(g[f"{key}_cmd"], arr[f"{key}_cmd"]):
            worst.append((key, "cmd", "differs"))
    return os.path.basename(path), worst


def verify_all(data_dir, workers):
    """Every golden run must be reproduced bit for bit from (IC, cmd) alone."""
    from multiprocessing import Pool
    runs = json.load(open(os.path.join(data_dir, "manifest.json")))["runs"]
    jobs = [os.path.join(data_dir, r["file"]) for r in runs]
    with Pool(workers, maxtasksperchild=5) as p:
        res = p.map(_verify_one, jobs, chunksize=1)
    bad = [(f, w) for f, w in res if w]
    for f, w in bad:
        print(f"NOT EXACT {f}: {w[:5]}")
    print(f"{len(res) - len(bad)} / {len(res)} runs reproduced bit for bit")
    return not bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden", help="a golden npz, or with --verify-all the data directory")
    ap.add_argument("--verify-all", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out")
    ap.add_argument("--perturb", default="none", choices=("none", "refuel", "dt"))
    a = ap.parse_args()
    if a.verify_all:
        sys.exit(0 if verify_all(a.golden, a.workers) else 1)
    arr, meta = replay(a.golden, a.perturb)
    np.savez_compressed(a.out, meta=json.dumps(meta), **arr)
    print(f"replayed {a.golden} ({a.perturb}) → {a.out}")


if __name__ == "__main__":
    main()
