"""auxiliary.py vs JSBSim 1.3.1, frame by frame.

    python tests/test_auxiliary.py [--device cuda] [--every 5]

For every sampled frame k ≥ 1 of every golden run (both aircraft of the duels), P gets what FGAuxiliary sees at
frame k: frame-k propagate state, atmosphere (run through our atmosphere.step), CG; and frame k−1 accelerations
(FGAccelerations runs after FGAuxiliary), with vBodyAccel = forces/fb?-total-lbs · (1 / inertia/mass-slugs) at k−1
(FGAccelerations::CalculateUVWdot: in.Force / in.Mass). Outputs compared against frame k.

Result (0925): 67 537 frames; Nx/Ny/Nz, pilot acceleration, h/b, load factor and aero uvw/pqr bit-exact; alpha, beta,
qbar, Mach, vc, ve, Re within a few ulp. Negative control: feeding frame-k (not k−1) accelerations fails 14 channels.
Tolerances: relative 1e-12 for everything (libm sin/cos/atan2/pow may differ by an ulp, and alpha-dot / beta-dot
divide small differences), with absolute floors for channels that pass through zero (listed in ATOL).
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpufdm import atmosphere, auxiliary  # noqa: E402
from goldenpairs import aircraft_keys, recorded_runs  # noqa: E402

CUR = (["velocities/u-fps", "velocities/v-fps", "velocities/w-fps", "velocities/p-rad_sec", "velocities/q-rad_sec",
        "velocities/r-rad_sec", "velocities/pi-rad_sec", "velocities/qi-rad_sec", "velocities/ri-rad_sec",
        "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps", "attitude/phi-rad",
        "attitude/theta-rad", "position/h-sl-ft", "position/h-agl-ft", "inertia/cg-x-in", "inertia/cg-y-in",
        "inertia/cg-z-in", "inertia/mass-slugs", "metrics/bw-ft", "metrics/cbarw-ft",
        "atmosphere/total-wind-north-fps", "atmosphere/total-wind-east-fps", "atmosphere/total-wind-down-fps"]
       + [f"metrics/{p}-{a}-in" for p in ("eyepoint", "aero-rp") for a in "xyz"])
PREV = ["accelerations/udot-ft_sec2", "accelerations/vdot-ft_sec2", "accelerations/wdot-ft_sec2",
        "accelerations/pidot-rad_sec2", "accelerations/qidot-rad_sec2", "accelerations/ridot-rad_sec2",
        "forces/fwz-aero-lbs", "forces/fbx-total-lbs", "forces/fby-total-lbs", "forces/fbz-total-lbs",
        "inertia/mass-slugs"]
OUT = ["velocities/vt-fps", "velocities/vtrue-kts", "aero/alpha-rad", "aero/beta-rad", "aero/alpha-deg",
       "aero/beta-deg", "aero/mag-beta-deg", "aero/alphadot-rad_sec", "aero/betadot-rad_sec", "aero/alphadot-deg_sec",
       "aero/betadot-deg_sec", "aero/Re", "aero/qbar-psf", "aero/qbarUW-psf", "aero/qbarUV-psf", "velocities/mach",
       "velocities/machU", "velocities/vg-fps", "flight-path/psi-gt-rad", "flight-path/gamma-rad",
       "flight-path/gamma-deg", "propulsion/tat-r", "propulsion/tat-c", "propulsion/pt-lbs_sqft", "velocities/vc-fps",
       "velocities/vc-kts", "velocities/ve-fps", "velocities/ve-kts", "accelerations/Nx", "accelerations/Ny",
       "accelerations/Nz", "accelerations/a-pilot-x-ft_sec2", "accelerations/a-pilot-y-ft_sec2",
       "accelerations/a-pilot-z-ft_sec2", "accelerations/n-pilot-x-norm", "accelerations/n-pilot-y-norm",
       "accelerations/n-pilot-z-norm", "aero/h_b-cg-ft", "aero/h_b-mac-ft", "forces/load-factor",
       "velocities/phidot-rad_sec", "velocities/thetadot-rad_sec", "velocities/psidot-rad_sec",
       "velocities/p-aero-rad_sec", "velocities/u-aero-fps", "velocities/v-aero-fps", "velocities/w-aero-fps"]
RTOL = 1e-12
ATOL = {"aero/beta": 1e-13, "aero/mag-beta": 1e-13, "aero/alphadot": 1e-12, "aero/betadot": 1e-12,
        "velocities/v": 1e-12, "accelerations/Ny": 1e-14, "accelerations/a-pilot-y": 1e-12,
        "accelerations/n-pilot-y": 1e-14, "velocities/phidot": 1e-14, "velocities/psidot": 1e-14,
        "velocities/thetadot": 1e-14, "flight-path/gamma": 1e-13, "accelerations/Nx": 1e-14,
        "accelerations/a-pilot-x": 1e-12, "accelerations/n-pilot-x": 1e-14}


def load_pairs(every):
    """(P_in, want): P_in has CUR at frame k and PREV at k−1 (plus Tl2b at k); want = every OUT at k."""
    cols, want = {}, {}
    for path in recorded_runs():
        z = np.load(path)
        for key in aircraft_keys(z):
            names = [str(x) for x in z[f"{key}_names"]]
            data = z[f"{key}_data"]
            const = dict(zip((str(x) for x in z[f"{key}_const_names"]), z[f"{key}_const_values"]))
            T = data.shape[0]
            k = np.arange(1, T, every)

            def col(n, idx):
                return data[idx, names.index(n)] if n in names else np.full(len(idx), const[n])
            for n in CUR:
                cols.setdefault(n, []).append(col(n, k))
            for n in PREV:
                cols.setdefault("prev:" + n, []).append(col(n, k - 1))
            tl2b = z[f"{key}_Tl2b"][k]
            for i in range(3):
                for j in range(3):
                    cols.setdefault(f"Tl2b[{i},{j}]", []).append(tl2b[:, i, j])
            for n in OUT:
                want.setdefault(n, []).append(col(n, k))
    cat = lambda d: {n: torch.as_tensor(np.concatenate(v), dtype=torch.float64) for n, v in d.items()}  # noqa: E731
    return cat(cols), cat(want)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    C, want = load_pairs(a.every)
    C = {n: v.to(a.device) for n, v in C.items()}
    N = C["velocities/u-fps"].numel()

    # sanity of the Tl2b layout: uvw ≈ Tl2b · v_NED (the IC wind is ~1e-13 fps, so ≈)
    vned = [C["velocities/v-north-fps"], C["velocities/v-east-fps"], C["velocities/v-down-fps"]]
    uvw = auxiliary._mv([[C[f"Tl2b[{i},{j}]"] for j in range(3)] for i in range(3)], vned)
    lay = max(float((uvw[i] - C[f"velocities/{c}-fps"]).abs().max()) for i, c in enumerate("uvw"))
    print(f"frames {N}; Tl2b layout check |Tl2b·v_ned − uvw| max {lay:.2e} fps")
    assert lay < 1e-6, "Tl2b is not NED→body row-major"

    P = {n: v for n, v in C.items() if not n.startswith("prev:")}
    for n in ("accelerations/udot-ft_sec2", "accelerations/vdot-ft_sec2", "accelerations/wdot-ft_sec2",
              "accelerations/pidot-rad_sec2", "accelerations/qidot-rad_sec2", "accelerations/ridot-rad_sec2",
              "forces/fwz-aero-lbs"):
        P[n] = C["prev:" + n]
    inv_m = 1.0 / C["prev:inertia/mass-slugs"]
    for ax in "xyz":
        P[f"_acc/body-accel-{ax}"] = C[f"prev:forces/fb{ax}-total-lbs"] * inv_m
    atmosphere.step(P)
    auxiliary.step(P)

    bad = []
    for n in OUT:
        g, w = P[n], want[n].to(a.device)
        per = 2 * np.pi if n == "flight-path/psi-gt-rad" else None
        d = g - w
        if per:
            d = (d + per / 2) % per - per / 2
        err = d.abs()
        atol = next((v for k, v in ATOL.items() if n.startswith(k)), 0.0)
        ok = bool(torch.all(err <= atol + RTOL * w.abs()))
        rel = float((err / w.abs().clamp_min(1e-300)).max())
        i = int(torch.argmax(err))
        print(f"  {'ok ' if ok else 'BAD'} {n:36s} max|err| {float(err.max()):.2e}  max rel {rel:.2e}"
              + ("" if ok else f"   worst: got {float(g[i]):.17g} want {float(w[i]):.17g}"))
        if not ok:
            bad.append(n)
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
