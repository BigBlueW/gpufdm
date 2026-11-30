"""gpufdm.geodesic.Geodesic.inverse against JSBSim 1.3.1's own GeographicLib (ref/jsbsim-1.3.1/src/GeographicLib, compiled
into tests/geodesic_ref/inverse_ref.cpp with g++), bit for bit, on random pairs of points and on every special case
the C++ branches on: same point, antipodes, near-antipodes (the astroid), meridians, the equator, the poles, short
lines, longitude differences at +-180, and a flattening of 0 (sphere). CPU, glibc transcendentals (tests/libm_glibc).

    python tests/test_geodesic.py [--n 200000] [--probe out.json]
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)


def build():
    src = os.path.join(ROOT, "ref", "jsbsim-1.3.1", "src")
    exe = os.path.join(os.environ.get("TMPDIR", "/tmp"), "gpufdm_inverse_ref")
    cmd = ["g++", "-O2", "-I" + src, "-o", exe, os.path.join(HERE, "geodesic_ref", "inverse_ref.cpp")] + \
          [os.path.join(src, "GeographicLib", f) for f in ("Geodesic.cpp", "GeodesicLine.cpp", "Math.cpp")]
    subprocess.run(cmd, check=True)
    return exe


def reference(exe, a, f, pts):
    out = subprocess.run([exe, repr(a), repr(f)], input=np.ascontiguousarray(pts, dtype=np.float64).tobytes(),
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float64).reshape(-1, 3)


def cases(rng, n):
    """(lat1, lon1, lat2, lon2) rows, degrees."""
    r = []
    u = rng.uniform
    r.append(np.stack([u(-90, 90, n), u(-180, 180, n), u(-90, 90, n), u(-180, 180, n)], 1))       # anywhere
    m = n // 4
    la, lo = u(-90, 90, m), u(-180, 180, m)
    r.append(np.stack([la, lo, la + u(-1, 1, m) * 10.0 ** u(-12, -1, m), lo + u(-1, 1, m) * 10.0 ** u(-12, -1, m)], 1))   # short
    la, lo = u(-89, 89, m), u(-180, 180, m)
    r.append(np.stack([la, lo, -la + u(-1, 1, m) * 10.0 ** u(-9, -0.5, m), lo + 180 + u(-1, 1, m) * 10.0 ** u(-9, 0.3, m)], 1))   # near antipodal
    la1, la2, lo = u(-90, 90, m), u(-90, 90, m), u(-180, 180, m)
    r.append(np.stack([la1, lo, la2, lo], 1))                                                      # same meridian
    r.append(np.stack([la1, lo, la2, lo + 180], 1))                                                # opposite meridians
    lo2 = u(-180, 180, m)
    r.append(np.stack([np.zeros(m), lo, np.zeros(m), lo2], 1))                                     # equator
    r.append(np.stack([np.zeros(m), lo, u(-1, 1, m) * 10.0 ** u(-14, -3, m), lo2], 1))             # almost on the equator
    r.append(np.stack([np.full(m, 90.0), lo, la2, lo2], 1))                                        # poles
    r.append(np.stack([np.full(m, -90.0), lo, la2, lo2], 1))
    r.append(np.stack([la1, lo, np.full(m, 90.0), lo2], 1))
    r.append(np.stack([la1, lo, np.full(m, -90.0), lo2], 1))
    r.append(np.stack([np.full(m, 90.0), lo, np.full(m, -90.0), lo2], 1))
    r.append(np.stack([la1, lo, la1, lo], 1))                                                      # the same point
    r.append(np.stack([la1, lo, -la1, lo + 180], 1))                                               # exact antipodes
    r.append(np.stack([la1, lo, -la1, lo - 180], 1))
    r.append(np.stack([la1, lo, la2, lo + rng.choice([-180.0, 180.0, 0.0, 360.0, -360.0], m)], 1))  # difference of 0, +-180, +-360
    r.append(np.stack([la1, lo, la2, lo + 180 * (1 - 10.0 ** u(-15, -2, m)) * rng.choice([-1.0, 1.0], m)], 1))
    r.append(np.stack([la1, lo, la2, lo + 10.0 ** u(-15, -2, m) * rng.choice([-1.0, 1.0], m)], 1))   # tiny longitude difference
    r.append(np.stack([la1, lo + 720 * u(-1, 1, m), la2, lo2 + 720 * u(-1, 1, m)], 1))             # longitudes outside +-180
    k = np.round(u(-4, 4, m))
    r.append(np.stack([np.round(la1 / 15) * 15, np.round(lo / 15) * 15, np.round(la2 / 15) * 15, np.round(lo2 / 15) * 15], 1))   # round numbers
    r.append(np.stack([la1, lo, -la1 * (1 + 10.0 ** u(-14, -6, m)), lo + 180], 1))                 # near-antipodal, near-meridian
    return np.concatenate(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--probe", default=None)
    a = ap.parse_args()
    import libm_glibc
    libm_glibc.patch_torch()
    from gpufdm import probe
    if a.probe:
        probe.ON = True
    from gpufdm.geodesic import Geodesic, _cbrt
    from gpufdm.inertial import A, B
    exe = build()
    rng = np.random.default_rng(5)
    ok = True
    # cbrt against glibc's
    import ctypes
    lm = ctypes.CDLL("libm.so.6")
    lm.cbrt.restype, lm.cbrt.argtypes = ctypes.c_double, [ctypes.c_double]
    x = rng.uniform(-1, 1, 200000) * 10.0 ** rng.uniform(-300, 300, 200000)
    g = np.array([lm.cbrt(v) for v in x])
    bad = int((_cbrt(torch.tensor(x)).numpy() != g).sum())
    print(f"cbrt: {bad} of {len(x)} differ from glibc")
    ok &= bad == 0
    ec = B / A
    for name, (aa, ff) in (("WGS84 ft (JSBSim's earth)", (A, 1 - ec)), ("sphere", (A, 0.0)), ("WGS84 m", (6378137.0, 1 / 298.257223563)),
                           ("a=1 f=0.1", (1.0, 0.1)), ("a=1 f=0.5", (1.0, 0.5)), ("a=1 f=0.9", (1.0, 0.9)),
                           ("a=1 f=0.99", (1.0, 0.99))):
        pts = cases(rng, a.n)
        ref = reference(exe, aa, ff, pts)
        g = Geodesic(aa, ff)
        got = np.empty_like(ref)
        T = torch.tensor(pts, dtype=torch.float64)
        for i in range(0, len(pts), 50000):
            t = T[i:i + 50000]
            s12, z1, z2 = g.inverse(t[:, 0], t[:, 1], t[:, 2], t[:, 3])
            got[i:i + 50000] = torch.stack([s12, z1, z2], 1).numpy()
        same = (got == ref) | (np.isnan(got) & np.isnan(ref))
        nbad = int((~same.all(1)).sum())
        print(f"{name}: {len(pts)} pairs, {nbad} differ (distance {int((~same[:, 0]).sum())}, azi1 {int((~same[:, 1]).sum())}, "
              f"azi2 {int((~same[:, 2]).sum())})")
        if nbad:
            ok = False
            for j in np.nonzero(~same.all(1))[0][:8]:
                print("   ", pts[j].tolist(), "C++", ref[j].tolist(), "gpufdm", got[j].tolist())
    if a.probe:
        import json
        json.dump({k: sorted(v) for k, v in probe.SEEN.items()}, open(a.probe, "w"))
    print("ALL PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
