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
