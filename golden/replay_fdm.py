"""Closed-loop replay: golden (initial state, commands) → a batched FDM stepping on its own → candidate npz → compare.

    python golden/replay_fdm.py --fdm gpufdm.fdm:FDM --device cuda --runs 'step_*,level_fc*' --out /tmp/cand
    python golden/replay_fdm.py --fdm golden.replay_fdm:JSBSimFDM \
        --device cpu --runs "split_s*" --out /tmp/cand   # reference FDM: must reproduce the golden exactly

Validated (0925): the JSBSimFDM reference over split_s, step_elevator_-1, throttle sweep, random_mild_1 (9 runs,
3 600 steps): 0 channels exceed tolerance in any run. CPU JSBSim baseline: ~880 aircraft-frames/s per process.
gpufdm.reset:FDM (RunIC + engine start from the IC, then FDM.step), --glibc --exact (0925): bit for bit on every
modeled channel through all 61 grid/manoeuvre runs (<= 60 s) and all 16 duel aircraft (300 s), once two 1-ulp
discrepancies in the table lookup and the spool rate were fixed (see the commit that adds tests/test_reset.py).
    python golden/replay_fdm.py --fdm gpufdm.reset:FDM --glibc --exact --runs '*' --out /tmp/cand

FDM interface (what the driver calls):
    sim = FDMClass(device, n)
    sim.reset_from_golden(P0)   # P0: {golden name: float64 tensor [n]} = frame 0 of each run (all channels, constants,
                                #     "Tl2b[i,j]", "Tec2b[i,j]", "Faero[i]", "Maero[i]"), plus "_ic[0..4]" (acN_ic)
      or sim.reset(ic)          # ic: float64 tensor [n, 5] (lat_deg, lon_deg, alt_ft, psi_deg, vc_kts), if the class
                                #     has no reset_from_golden (gpufdm.reset:FDM: RunIC + engine start from the IC)
    sim.unmodeled               # optional: property names the FDM carries but never computes (not recorded)
    sim.reset(ic, refuel=r)     # when some run has propulsion/refuel = 1 from the start (r: [n] bool)
    sim.set_refuel(rows)        # switch propulsion/refuel on for these rows before this step (golden refuel_on_frame)
    sim.step(cmd)               # cmd: float64 tensor [n, 4] = aileron, elevator, rudder, throttle cmd-norm (golden
                                #     acN_cmd, already clamped); advances one 1/60 s frame and fills sim.P
    sim.P                       # {property name: tensor [n]} after the step
Each batch element is one (run, aircraft) sequence. Runs of different length are batched together: after a run's last
command the driver keeps feeding its last command (those frames are not recorded).

Output: one candidate npz per run in the golden format (acN_names / acN_data, every golden channel the FDM produced,
including "Tl2b[i,j]" etc. if present in sim.P), then compare.compare() per run and a summary:
    per run: frames compared, # channels exceeding tolerance, first exceedance (s) and channel;
    per key channel (altitude, airspeed, attitude, alpha): time to first exceed tolerance, across runs.
"""
import argparse
import importlib
import json
import os
import re
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import compare as CMP  # noqa: E402

DATA = os.path.join(HERE, "data")
EXTRA = {"Tl2b": (3, 3), "Tec2b": (3, 3), "Faero": (3,), "Maero": (3,)}
KEY = ["position/h-sl-ft", "velocities/vt-fps", "attitude/phi-deg", "attitude/theta-deg", "attitude/psi-deg",
       "aero/alpha-deg", "propulsion/engine/thrust-lbs", "propulsion/total-fuel-lbs"]


def load_sequences(pattern):
    """[(run_file, key, names, data[T,C], const{}, cmd[T-1,4], ic[5], extras{name: [T]})] for every matching run."""
    import fnmatch
    man = json.load(open(os.path.join(DATA, "manifest.json")))["runs"]
    pats = pattern.split(",")
    seqs = []
    for r in man:
        if not any(fnmatch.fnmatch(r["tag"], p) for p in pats):
            continue
        path = os.path.join(DATA, r["file"])
        z = np.load(path)
        for key in sorted({k.split("_")[0] for k in z.files if re.match(r"ac\d+_", k)}):
            ex = {}
            for x, shp in EXTRA.items():
                a = z[f"{key}_{x}"]
                for ij in np.ndindex(*shp):
                    ex[f"{x}[{','.join(map(str, ij))}]"] = a[(slice(None),) + ij]
            seqs.append(dict(file=path, tag=r["tag"], key=key, names=[str(n) for n in z[f"{key}_names"]],
                             refuel=bool(r.get("refuel", False)), refuel_on_frame=r.get("refuel_on_frame"),
                             data=z[f"{key}_data"],
                             const=dict(zip((str(n) for n in z[f"{key}_const_names"]), z[f"{key}_const_values"])),
                             cmd=z[f"{key}_cmd"], ic=z[f"{key}_ic"], extra=ex))
    return seqs


def frame0(seqs, device):
    P0 = {}
    names = set()
    for s in seqs:
        names |= set(s["names"]) | set(s["const"]) | set(s["extra"])
    for n in sorted(names):
        vals = []
        for s in seqs:
            if n in s["names"]:
                vals.append(s["data"][0, s["names"].index(n)])
            elif n in s["const"]:
                vals.append(s["const"][n])
            elif n in s["extra"]:
                vals.append(s["extra"][n][0])
            else:
                vals.append(np.nan)
        P0[n] = torch.tensor(vals, dtype=torch.float64, device=device)
    for i in range(5):
        P0[f"_ic[{i}]"] = torch.tensor([s["ic"][i] for s in seqs], dtype=torch.float64, device=device)
    return P0


def replay(FDMClass, seqs, device, record=None):
    """Step the FDM through every sequence's commands. Returns {seq index: (names, data[T, C])}."""
    n = len(seqs)
    T = max(s["cmd"].shape[0] for s in seqs) + 1
    names = record or sorted(set().union(*[set(s["names"]) | set(s["extra"]) for s in seqs]))
    cmd = np.zeros((T - 1, n, 4))
    for j, s in enumerate(seqs):
        c = s["cmd"]
        cmd[:c.shape[0], j] = c
        cmd[c.shape[0]:, j] = c[-1]
    cmd = torch.as_tensor(cmd, dtype=torch.float64, device=device)
    sim = FDMClass(device, n)
    P0 = frame0(seqs, device)
    refuel = torch.tensor([s["refuel"] for s in seqs], device=device)
    on = {}                                              # frame → rows whose propulsion/refuel is switched on there
    for j, s in enumerate(seqs):
        if s.get("refuel_on_frame") is not None:
            on.setdefault(int(s["refuel_on_frame"]), []).append(j)
    if hasattr(sim, "reset_from_golden"):
        sim.reset_from_golden(P0)
    elif bool(refuel.any()) or on:
        sim.reset(torch.stack([P0[f"_ic[{i}]"] for i in range(5)], dim=1), refuel=refuel)
    else:
        sim.reset(torch.stack([P0[f"_ic[{i}]"] for i in range(5)], dim=1))
    skip = getattr(sim, "unmodeled", set())          # properties the FDM carries but never computes
    got = [nm for nm in names if nm in sim.P and nm not in skip]
    buf = torch.full((T, len(got), n), float("nan"), dtype=torch.float64, device=device)
    buf[0] = torch.stack([sim.P[nm] for nm in got])
    t0 = time.time()
    for k in range(T - 1):
        if k in on:
            sim.set_refuel(torch.tensor(on[k], device=device))
        sim.step(cmd[k])
        buf[k + 1] = torch.stack([sim.P[nm].to(torch.float64) for nm in got])
    dt = time.time() - t0
    buf = buf.cpu().numpy()
    out = {}
    for j, s in enumerate(seqs):
        Tj = s["cmd"].shape[0] + 1
        out[j] = (got, buf[:Tj, :, j])
    return out, dict(steps=T - 1, batch=n, seconds=dt, frames_per_s=(T - 1) * n / max(dt, 1e-9))


def write_candidates(seqs, res, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    by_file = {}
    for j, s in enumerate(seqs):
        names, data = res[j]
        by_file.setdefault(s["file"], {})[f"{s['key']}_names"] = np.array(names)
        by_file[s["file"]][f"{s['key']}_data"] = data
    paths = {}
    for f, arr in by_file.items():
        p = os.path.join(out_dir, os.path.basename(f))
        np.savez_compressed(p, meta=json.dumps({"candidate_of": os.path.basename(f)}), **arr)
        paths[f] = p
    return paths


def summarize(paths, table=CMP.DEFAULT_TOL):
    rows_all = []
    print(f"{'run':46s} {'frames':>6s} {'>tol':>5s} {'first exceed':>12s}  channel")
    for g, c in paths.items():
        rows, info = CMP.compare(g, c, table)
        rows_all += [dict(r, run=os.path.basename(g)) for r in rows]
        bad = [r for r in rows if r["first_exceed"] is not None]
        T = min(v["frames_compared"] or 0 for v in info.values())
        first = bad[0] if bad else None
        fe = "%.3fs" % first["first_exceed_s"] if first else "—"
        ch = first["channel"] if first else ""
        print(f"{os.path.basename(g)[:46]:46s} {T:6d} {len(bad):5d} {fe:>12s}  {ch}")
    print("\nkey channels, first exceedance over runs (s; '—' = never):")
    for k in KEY:
        ts = [r["first_exceed_s"] for r in rows_all if r["channel"] == k]
        if ts:
            fin = [t for t in ts if t is not None]
            tail = f"exceeded in {len(fin):3d}, earliest {min(fin):.3f}s" if fin else "never exceeded"
            print(f"  {k:36s} runs {len(ts):3d}  {tail}")
    return rows_all


# ---------------------------------------------------------------- reference FDM: CPU JSBSim behind the same interface

class JSBSimFDM:
    """n independent CPU JSBSim instances set up exactly like golden/record.py (golden/driver.py). Replaying the
    golden commands through it must reproduce the golden bit for bit — that validates this driver end to end."""

    def __init__(self, device, n):
        import driver as D
        import record as R
        self.R = R
        self.device, self.n = device, n
        self.ac = [D.Aircraft() for _ in range(n)]
        self.P = {}

    def _read(self):
        names = self.rec_names
        vals = np.array([[ac.fdm[nm] for nm in names] for ac in self.ac]).T
        self.P = {nm: torch.as_tensor(vals[i], dtype=torch.float64, device=self.device) for i, nm in enumerate(names)}
        for key, getter in (("Tl2b", lambda a: a.fdm.get_propagate().get_Tl2b()),
                            ("Tec2b", lambda a: a.fdm.get_propagate().get_Tec2b())):
            M = np.array([np.array(getter(a)).reshape(3, 3) for a in self.ac])
            for i in range(3):
                for j in range(3):
                    self.P[f"{key}[{i},{j}]"] = torch.as_tensor(M[:, i, j], dtype=torch.float64, device=self.device)

    def reset(self, ic, refuel=None):
        ic = ic.cpu().numpy()
        rf = [False] * len(self.ac) if refuel is None else [bool(x) for x in refuel.cpu()]
        for a, row, r in zip(self.ac, ic, rf):
            a.reset(*row, refuel=r)
        self.rec_names = [nm for nm in self.R.Recorder(self.ac[0].fdm).names]
        self._read()

    def set_refuel(self, rows):
        for j in rows.tolist():
            self.ac[j].fdm["propulsion/refuel"] = 1

    def step(self, cmd):
        cmd = cmd.cpu().numpy()
        for a, c in zip(self.ac, cmd):
            a.command(c)
            a.step()
        self._read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fdm", default="gpufdm.fdm:FDM", help="module:Class implementing the interface above")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--runs", default="*", help="comma-separated globs over run tags (duels are long: 18 001 frames)")
    ap.add_argument("--out", required=True, help="directory for candidate npz files")
    ap.add_argument("--json", help="write every per-channel row here")
    ap.add_argument("--glibc", action="store_true",
                    help="CPU with torch transcendentals routed through glibc (tests/libm_glibc.py): exact arithmetic check")
    ap.add_argument("--exact", action="store_true", help="compare bit for bit (zero tolerance) instead of the table")
    ap.add_argument("--data", default=None, help="golden directory (default golden/data), e.g. runs recorded with JSBSIM_AIRCRAFT_PATH")
    a = ap.parse_args()
    if a.data:
        global DATA
        DATA = a.data
    if a.glibc:
        sys.path.insert(0, os.path.join(os.path.dirname(HERE), "tests"))
        import libm_glibc
        libm_glibc.patch_torch()
        a.device = "cpu"
    mod, cls = a.fdm.split(":")
    FDMClass = getattr(importlib.import_module(mod), cls)
    seqs = load_sequences(a.runs)
    assert seqs, f"no golden runs match {a.runs}"
    print(f"{len(seqs)} sequences from {len({s['file'] for s in seqs})} runs, device {a.device}")
    res, perf = replay(FDMClass, seqs, a.device)
    print(f"stepped {perf['steps']} frames × batch {perf['batch']} in {perf['seconds']:.1f} s "
          f"({perf['frames_per_s']:.0f} aircraft-frames/s)")
    paths = write_candidates(seqs, res, a.out)
    rows = summarize(paths, [("*", 0.0, 0.0)] if a.exact else CMP.DEFAULT_TOL)
    if a.json:
        json.dump(dict(perf=perf, rows=rows), open(a.json, "w"), indent=0)


if __name__ == "__main__":
    main()
