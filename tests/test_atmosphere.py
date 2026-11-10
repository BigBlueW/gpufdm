"""atmosphere.py vs JSBSim 1.3.1, frame by frame: feed golden position/h-sl-ft, compare every atmosphere/* output.

    python tests/test_atmosphere.py [--device cuda] [--every 7]

Pure function of h, so every sampled frame of every golden run is one batch element (5 000–30 000 ft ICs, dives to
300 ft, zooms). Also a synthetic sweep 0–90 000 ft (every layer up to the stratopause) against CPU JSBSim itself.
Tolerance: relative 4e-15 (pressure/density altitude: 1e-8 ft absolute, see check()) (a few ulp; pow/exp differ from glibc by an ulp at most) — anything structural (wrong layer,
wrong constant, geometric vs geopotential) is orders of magnitude bigger.
"""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpufdm import atmosphere  # noqa: E402
from gpufdm.golden_io import load_frames, runs  # noqa: E402

OUT = ["T-R", "P-psf", "rho-slugs_ft3", "a-fps", "theta", "sigma", "delta", "a-ratio", "pressure-altitude",
       "density-altitude", "T-sl-R", "rho-sl-slugs_ft3", "a-sl-fps", "P-sl-psf", "saturated-vapor-pressure-psf",
       "vapor-pressure-psf", "RH", "vapor-fraction-ppm", "dew-point-R", "delta-T", "SL-graded-delta-T"]
RTOL = 4e-15
ATOL_ALT = 1e-8        # ft


def check(P, want, label):
    bad = []
    for k in OUT:
        name = "atmosphere/" + k
        g, w = P[name], want[name].to(P[name].device)
        err = (g - w).abs()
        # pressure/density altitude invert p (or rho): (Tmb/L)·((p/Pb)^e − 1) turns a 1-ulp difference in p into
        # ~3e-11 ft absolute. Judge them in feet.
        tol = RTOL * w.abs() + (ATOL_ALT if k.endswith("-altitude") else 1e-300)
        ok = bool(torch.all(err <= tol))
        rel = float((err / w.abs().clamp_min(1e-300)).max())
        print(f"  {'ok ' if ok else 'BAD'} {label:6s} {name:42s} max rel {rel:.2e}  max abs {float(err.max()):.2e}")
        if not ok:
            bad.append(name)
    return bad


def sweep_truth(hs):
    """CPU JSBSim's own atmosphere at arbitrary geometric altitudes (sets the IC, runs run_ic, reads properties)."""
    import jsbsim
    jsbsim.FGJSBBase().debug_lvl = 0
    f = jsbsim.FGFDMExec(None)
    f.set_debug_level(0)
    f.load_model("f16")
    rows, got_h = [], []
    for h in hs:
        f["ic/h-sl-ft"] = h
        f["ic/vc-kts"] = 300.0
        f.run_ic()
        got_h.append(f["position/h-sl-ft"])
        rows.append([f["atmosphere/" + k] for k in OUT])
    want = {"atmosphere/" + k: torch.tensor([r[i] for r in rows], dtype=torch.float64) for i, k in enumerate(OUT)}
    return torch.tensor(got_h, dtype=torch.float64), want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--every", type=int, default=7)
    a = ap.parse_args()
    bad = []

    P0, _ = load_frames(runs(), every=a.every, device=a.device)
    want = {k: v.clone() for k, v in P0.items() if k.startswith("atmosphere/")}
    P = {"position/h-sl-ft": P0["position/h-sl-ft"]}
    atmosphere.step(P)
    h = P0["position/h-sl-ft"]
    print(f"golden frames: {h.numel()} (h {float(h.min()):.0f}–{float(h.max()):.0f} ft), device {a.device}")
    bad += check(P, want, "golden")

    h_sw, want_sw = sweep_truth(np.concatenate([np.linspace(0, 90000, 181), [36089.2388, 36089.25, 65616.7979,
                                                                              11000 / 0.3048, 20000 / 0.3048]]))
    P = {"position/h-sl-ft": h_sw.to(a.device)}
    atmosphere.step(P)
    print(f"sweep: {h_sw.numel()} altitudes 0–90 000 ft incl. layer boundaries")
    bad += check(P, want_sw, "sweep")

    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
