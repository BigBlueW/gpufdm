"""Compare a candidate trajectory against a golden one (format: golden/record.py docstring).

    python golden/compare.py golden/data/RUN.npz cand.npz [--tol tol.json] [--channels 'aero/*,velocities/*']
                             [--json report.json] [--top 40]

The candidate needs only `acN_names` (C',) and `acN_data` (T', C') for the aircraft it simulates; any subset of
channels works (a module-by-module port can start with atmosphere/*, then fcs/*-pos-rad, then aero/coefficient/*, ...).
Constant golden channels (acN_const_*) and the extra arrays (Tl2b, Tec2b, Faero, Maero, flattened as e.g.
"Tl2b[0,2]", "Faero[1]") are compared too when the candidate provides them under the same names.

Per channel: max |err|, RMS, |err| at t = 1, 5, 10, 30, 60 s, and the **first frame |err| > tol**,
tol = abs + rel·|golden|, from the first matching glob in the tolerance table (defaults below, override with --tol).
Channels are listed by first exceedance (earliest first) — the earliest failing channel is usually the root cause:
e.g. fcs/elevator-pos-rad diverging before aero/coefficient/CLalpha before velocities/q-rad_sec.
Exit code 0 = every compared channel stayed within tolerance for the whole run, 1 = some channel exceeded.
"""
import argparse
import fnmatch
import json
import sys

import numpy as np

DT = 1.0 / 60.0

# (glob, abs, rel). First match wins. Units are JSBSim's (ft, fps, deg, rad, lbs, slugs, psf, R).
# These are "a faithful port should stay inside this for the first seconds" values, not physics-derived bounds;
# the point of the report is *when* each channel leaves them. Tighten / loosen per stage with --tol.
DEFAULT_TOL = [
    ("position/lat-*", 1e-7, 0.0), ("position/long-*", 1e-7, 0.0),
    ("position/*-ft", 0.5, 0.0), ("position/*", 1e-3, 1e-6),
    ("attitude/*-deg", 0.05, 0.0), ("attitude/*-rad", 1e-3, 0.0),
    ("velocities/*-rad_sec", 1e-3, 0.0), ("velocities/*", 0.1, 1e-5),
    ("aero/alpha*", 0.05, 0.0), ("aero/beta*", 0.05, 0.0), ("aero/qbar*", 0.0, 1e-4),
    ("aero/coefficient/*", 1e-4, 1e-4), ("aero/*", 1e-4, 1e-4),
    ("accelerations/n-pilot-*", 0.01, 0.0), ("accelerations/*", 0.05, 1e-4),
    ("atmosphere/*", 0.0, 1e-6),
    ("fcs/*", 1e-4, 1e-4),
    ("propulsion/engine/thrust-lbs", 5.0, 1e-3), ("propulsion/engine/n2", 0.05, 0.0),
    ("propulsion/engine/n1", 0.05, 0.0),
    ("propulsion/*fuel*", 0.5, 0.0), ("propulsion/tank*contents*", 0.5, 0.0), ("propulsion/*", 1e-3, 1e-4),
    ("forces/*", 1.0, 1e-3), ("moments/*", 5.0, 1e-3), ("Faero*", 1.0, 1e-3), ("Maero*", 5.0, 1e-3),
    ("inertia/*", 1e-3, 1e-5), ("T*2b*", 1e-5, 0.0),
    ("flight-path/*", 1e-4, 1e-5),
    ("*", 1e-9, 1e-6),
]
MARKS_S = (1, 5, 10, 30, 60)
# Angles compared modulo their period (phi 179.9 vs -179.9 is 0.2°, not 359.8°).
PERIODIC = [("attitude/*-deg", 360.0), ("attitude/*-rad", 2 * np.pi), ("flight-path/psi-gt-rad", 2 * np.pi)]
EXTRA = {"Tl2b": (3, 3), "Tec2b": (3, 3), "Faero": (3,), "Maero": (3,)}


def channels(npz, key):
    """name → (T,) or scalar array for one aircraft, including constants and flattened extra arrays."""
    out = {}
    if f"{key}_names" not in npz:
        return out
    names, data = npz[f"{key}_names"], npz[f"{key}_data"]
    for j, n in enumerate(names):
        out[str(n)] = data[:, j]
    if f"{key}_const_names" in npz:
        for n, v in zip(npz[f"{key}_const_names"], npz[f"{key}_const_values"]):
            out[str(n)] = np.float64(v)
    for x, shp in EXTRA.items():
        k = f"{key}_{x}"
        if k in npz:
            a = npz[k]
            for idx in np.ndindex(*shp):
                out[f"{x}[{','.join(map(str, idx))}]"] = a[(slice(None),) + idx]
    return out


def tol_for(name, table):
    for pat, a, r in table:
        if fnmatch.fnmatch(name, pat):
            return a, r
    return 0.0, 0.0


def compare(golden, cand, table=DEFAULT_TOL, only=None):
    g, c = np.load(golden, allow_pickle=False), np.load(cand, allow_pickle=False)
    rows, info = [], {}
    for i in range(4):
        key = f"ac{i}"
        gc, cc = channels(g, key), channels(c, key)
        if not gc or not cc:
            continue
        common = sorted(set(gc) & set(cc))
        if only:
            common = [n for n in common if any(fnmatch.fnmatch(n, p) for p in only)]
        T = None
        for n in common:
            gv, cv = gc[n], cc[n]
            if np.ndim(gv) == 0 and np.ndim(cv) == 0:
                gv, cv = np.array([gv]), np.array([cv])
            elif np.ndim(gv) == 0:
                gv = np.full(len(cv), gv)
            elif np.ndim(cv) == 0:
                cv = np.full(len(gv), cv)
            m = min(len(gv), len(cv))
            if not (np.ndim(gc[n]) == 0 and np.ndim(cc[n]) == 0):      # constants on both sides don't bound T
                T = m if T is None else min(T, m)
            gv, cv = gv[:m], cv[:m]
            d = cv - gv
            per = next((P for pat, P in PERIODIC if fnmatch.fnmatch(n, pat)), None)
            if per:
                d = (d + per / 2) % per - per / 2
            err = np.abs(d)
            a, r = tol_for(n, table)
            bad = np.nonzero(err > a + r * np.abs(gv))[0]
            nanc = np.nonzero(~np.isfinite(cv))[0]
            first = int(min(bad[0] if len(bad) else m, nanc[0] if len(nanc) else m))
            rows.append(dict(ac=key, channel=n, frames=m, max_err=float(np.nanmax(err)) if m else 0.0,
                             rms=float(np.sqrt(np.nanmean(err ** 2))) if m else 0.0,
                             at={f"{s}s": float(err[int(s / DT)]) for s in MARKS_S if int(s / DT) < m},
                             tol_abs=a, tol_rel=r, first_exceed=(first if first < m else None),
                             first_exceed_s=(first * DT if first < m else None)))
        info[key] = dict(golden_channels=len(gc), candidate_channels=len(cc), compared=len(common),
                         missing_in_candidate=len(set(gc) - set(cc)), frames_compared=T,
                         golden_frames=int(g[f"{key}_data"].shape[0]),
                         candidate_frames=int(c[f"{key}_data"].shape[0]) if f"{key}_data" in c else None)
    rows.sort(key=lambda r: (r["first_exceed"] is None, r["first_exceed"] or 0, -r["max_err"]))
    return rows, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("golden")
    ap.add_argument("candidate")
    ap.add_argument("--tol", help="JSON list of [glob, abs, rel], tried before the defaults")
    ap.add_argument("--channels", default="", help="comma-separated globs; default = every common channel")
    ap.add_argument("--json", help="write the full per-channel report here")
    ap.add_argument("--top", type=int, default=40)
    a = ap.parse_args()
    table = ([tuple(x) for x in json.load(open(a.tol))] if a.tol else []) + DEFAULT_TOL
    rows, info = compare(a.golden, a.candidate, table, [p for p in a.channels.split(",") if p] or None)
    for k, v in info.items():
        print(f"{k}: compared {v['compared']} channels over {v['frames_compared']} frames "
              f"(golden {v['golden_frames']} frames / {v['golden_channels']} ch, candidate {v['candidate_frames']} / "
              f"{v['candidate_channels']} ch, {v['missing_in_candidate']} golden channels not in candidate)")
    bad = [r for r in rows if r["first_exceed"] is not None]
    print(f"{len(bad)} / {len(rows)} channels exceed tolerance")
    hdr = f"{'ac':4s} {'channel':46s} {'first>tol':>10s} {'max|err|':>11s} " + " ".join(f"{s:>9d}s" for s in MARKS_S)
    print(hdr)
    for r in rows[:a.top]:
        fe = "—" if r["first_exceed_s"] is None else f"{r['first_exceed_s']:.3f}s"
        marks = " ".join(f"{r['at'].get(f'{s}s', float('nan')):10.3g}" for s in MARKS_S)
        print(f"{r['ac']:4s} {r['channel'][:46]:46s} {fe:>10s} {r['max_err']:11.4g} {marks}")
    if a.json:
        json.dump(dict(golden=a.golden, candidate=a.candidate, info=info, channels=rows), open(a.json, "w"), indent=1)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
