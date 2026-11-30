"""Branch probe: which outcomes of the data-dependent branches a run actually exercised.

    from gpufdm import probe
    probe.ON = True                  # off by default: hit() is then a single global check (no host sync)
    ... run ...
    probe.SEEN                       # {name: {True, False}} outcomes seen per branch
    probe.declared()                 # every hit() name in the gpufdm sources (to list the ones never reached)

A batched port replaces `if` by torch.where, so line coverage says nothing: hit(name, mask) records whether any row
took the branch (True) and whether any row did not (False). tools/branch_coverage.py merges runs and reports, for
each declared branch, which outcomes real JSBSim comparisons (tools/vs_jsbsim.py) have covered.
"""
import os
import re

import torch

ON = False
SEEN = {}


# Declared branches no input can reach, with the reason (tools/branch_coverage.py lists them apart from "not verified").
UNREACHABLE = {
    "turbine.run_to_off": (
        "FGTurbine.cpp (1.3.1) Run() lines 268-269 (`if (Cutoff) phase = tpOff; if (Starved) phase = tpOff;`) only "
        "execute when the switch at line 160 picked tpRun; Calculate() lines 150 and 152 already forced tpOff for "
        "Cutoff (phase != tpSpinUp) and for Starved, and nothing between those lines and Run() changes either flag"),
    "geodesic.meridian_demoted": (
        "Geodesic.cpp (1.3.1) GenInverse: a meridional geodesic is given up (`meridian = false`) only when sig12 >= 1 and "
        "m12x < 0, which the source comments as \"prolate and too close to anti-podal\"; for f >= 0 (the only case "
        "ported) no input reached it: not in tests/test_geodesic.py (millions of meridional / antipodal / near-antipodal "
        "pairs on ellipsoids with f from 0 to 0.99), not in the waypoint runs"),
}


def hit(name, mask=True):
    if not ON:
        return
    s = SEEN.setdefault(name, set())
    if torch.is_tensor(mask):
        if mask.dtype != torch.bool:
            mask = mask != 0
        if bool(mask.any()):
            s.add(True)
        if bool((~mask).any()):
            s.add(False)
    else:
        s.add(bool(mask))


def declared():
    here = os.path.dirname(os.path.abspath(__file__))
    out = set()
    for fn in os.listdir(here):
        if fn.endswith(".py") and fn != "probe.py":
            out |= set(re.findall(r'probe\.hit\("([^"]+)"', open(os.path.join(here, fn)).read()))
    from gpufdm.fcs import SUPPORTED
    out.discard("fcs.type:")
    return out | {"fcs.type:" + t for t in SUPPORTED}
