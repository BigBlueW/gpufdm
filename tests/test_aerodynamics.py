"""Aerodynamics module vs golden: every aero coefficient term, the body forces (GetForces) and MRC moments.

    python tests/test_aerodynamics.py [--cuda]

Inputs come straight from the golden frames (qbar, alpha, beta, mach, pqr-aero, fcs positions, h_b-mac, ...),
so this checks only the XML interpreter + the axis transform, nothing upstream.
"""
import os
import sys

import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gpufdm.aerodynamics import Aerodynamics  # noqa: E402
from gpufdm.golden_io import load_frames  # noqa: E402
from gpufdm.model import f16_root  # noqa: E402


def rel_err(a, b):
    scale = torch.clamp(b.abs().max(), min=1e-9)
    return float((a - b).abs().max() / scale)


def main():
    dev = "cuda" if "--cuda" in sys.argv and torch.cuda.is_available() else "cpu"
    P, extra = load_frames(every=11, device=dev)
    n = next(iter(P.values())).shape[0]
    golden = {k: v.clone() for k, v in P.items() if k.startswith("aero/coefficient/") or k.startswith("aero/function/")}
    for k in golden:
        del P[k]
    golden_cg = {f"moments/{a}-aero-lbsft": P.pop(f"moments/{a}-aero-lbsft") for a in "lmn"}
    aero = Aerodynamics(f16_root(), device=dev)
    aero.step(P)

    worst = []
    for k, g in golden.items():
        worst.append((rel_err(P[k], g), k))
    worst.sort(reverse=True)
    F = torch.stack([P[f"forces/fb{a}-aero-lbs"] for a in "xyz"], 1)
    M = torch.stack([P[f"aero/M{a}-mrc-lbsft"] for a in "xyz"], 1)
    Mcg = torch.stack([P[f"moments/{a}-aero-lbsft"] for a in "lmn"], 1)
    ef, em = rel_err(F, extra["Faero"]), rel_err(M, extra["Maero"])
    gcg = torch.stack([golden_cg[f"moments/{a}-aero-lbsft"] for a in "lmn"], 1)
    ecg = rel_err(Mcg, gcg)
    print(f"frames {n} on {dev}; {len(golden)} aero terms")
    for e, k in worst[:5]:
        print(f"  {e:.2e}  {k}")
    print(f"  forces (body) rel err {ef:.2e}; MRC moments {em:.2e}; moments about the CG {ecg:.2e}")
    assert worst[0][0] < 1e-9, worst[:3]
    assert ef < 1e-9 and em < 1e-9 and ecg < 1e-9, (ef, em, ecg)
    print("ok")


if __name__ == "__main__":
    main()
