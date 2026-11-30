"""Tensor operations per frame, by module (a stand-in for the kernel count: every aten op is one or more kernels).

    python tools/count_ops.py [--root DIR] [--aircraft f16] [--graph-diag]

--root: another checkout of gpufdm (e.g. the F-16-only master) to count the same way. Runs on the CPU with 8 aircraft.
"""
import argparse
import collections
import os
import sys

import torch
from torch.utils._python_dispatch import TorchDispatchMode

ap = argparse.ArgumentParser()
ap.add_argument("--root", default=os.getcwd())
ap.add_argument("--aircraft", default=None)
ap.add_argument("--diagnostics", action="store_true")
ap.add_argument("--top", type=int, default=12)
ap.add_argument("--incl", type=int, default=0, help="also list the N functions with the most ops under them (inclusive)")
ap.add_argument("--phase", default=None, help="list the most frequent ops of this phase (default: the largest)")
a = ap.parse_args()
sys.path.insert(0, a.root)
import inspect

from gpufdm import (accelerations, atmosphere, auxiliary, inertial, propagate)  # noqa: E402
from gpufdm.reset import FDM  # noqa: E402


# view-like ops: no kernel is launched
VIEWS = {"select", "slice", "expand", "unsqueeze", "squeeze", "transpose", "t", "permute", "view", "_unsafe_view",
         "reshape", "as_strided", "diagonal", "unbind", "split", "narrow", "detach", "alias", "lift_fresh", "expand_as",
         "flatten", "unflatten", "movedim", "view_as", "unfold", "split_with_sizes", "chunk", "_reshape_alias"}


class Counter(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.phase = "other"
        self.n = collections.Counter()
        self.ops = collections.defaultdict(collections.Counter)
        self.incl = collections.Counter()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func)
        if func.overloadpacket.__name__ not in VIEWS:
            self.n[self.phase] += 1
            self.ops[self.phase][name] += 1
            if a.incl:
                seen = set()
                f = sys._getframe(1)
                while f is not None:
                    fn = f.f_code.co_filename
                    if "/gpufdm/" in fn and "tools" not in fn:
                        key = f"{os.path.basename(fn)}:{f.f_code.co_name}"
                        if key not in seen:
                            seen.add(key)
                            self.incl[key] += 1
                    f = f.f_back
        return func(*args, **(kwargs or {}))


C = Counter()


def wrap(obj, attr, label):
    f = getattr(obj, attr)

    def g(*args, **kw):
        old = C.phase
        C.phase = label
        try:
            return f(*args, **kw)
        finally:
            C.phase = old
    setattr(obj, attr, g)


kw = {"aircraft": a.aircraft} if a.aircraft else {}
if "diagnostics" in inspect.signature(FDM.__init__).parameters:
    kw["diagnostics"] = a.diagnostics
n = 8
if "n" in inspect.signature(FDM.__init__).parameters:
    kw["n"] = n
sim = FDM("cpu", **kw)
ic = torch.tensor([[30.0, 10.0, 15000.0, 90.0, 340.0]] * n, dtype=torch.float64)
sim.reset(ic)
cmd = torch.zeros(n, 4, dtype=torch.float64)
cmd[:, 3] = 0.8
sim.step(cmd)
for mod, fn in ((propagate, "step"), (inertial, "step"), (atmosphere, "step"), (auxiliary, "step"),
                (accelerations, "aircraft_step"), (accelerations, "step")):
    wrap(mod, fn, mod.__name__.split(".")[-1] + "." + fn)
for obj, label in ((sim.fcs, "fcs"), (getattr(sim, "mb", None), "massbalance"), (sim.prop, "propulsion"),
                   (sim.aero, "aero"), (getattr(sim, "ext", None), "external"), (getattr(sim, "ground", None), "ground")):
    if obj is not None and hasattr(obj, "step"):
        wrap(obj, "step", label)
if hasattr(sim, "mb") is False:
    from gpufdm import massbalance
    wrap(massbalance, "step", "massbalance")
with C:
    sim.step(cmd)
tot = sum(C.n.values())
print(f"{tot} tensor ops per frame ({os.path.basename(a.root.rstrip('/')) or a.root}, {a.aircraft or 'f16'})")
for k, v in C.n.most_common():
    print(f"  {k:24s} {v:5d}")
if a.top:
    print("most frequent ops in the largest phase:")
    big = a.phase or C.n.most_common(1)[0][0]
    for k, v in C.ops[big].most_common(a.top):
        print(f"    {v:5d} {k}")
if a.incl:
    print("functions with the most ops under them (inclusive):")
    for k, v in C.incl.most_common(a.incl):
        print(f"  {v:5d} {k}")
