"""Test-only: route torch's float64 transcendentals through Python's math module (= the glibc libm CPU JSBSim links),
element by element. CPU only and slow; used to separate "arithmetic ported exactly" from "libm differs".

Why not numpy: on AVX-512 machines numpy's float64 sin/cos/exp/log go through SVML, not glibc (1 ulp apart in a few %
of arguments). torch's own CPU sin/cos differ from glibc in ~0.1 % and its CPU sqrt is not always correctly rounded;
CUDA's differ in ~10 %.
"""
import ctypes
import math

import numpy as np
import torch


def _safe(g):
    """Python's math raises where C returns a value: overflow → ±inf (exp, pow), a pole → inf (pow(0, y < 0)),
    a domain error → nan (torch.where evaluates both branches; the unused one may be invalid)."""
    def h(*a):
        try:
            return g(*a)
        except OverflowError:
            if g is math.pow:
                x, y = a
                odd = float(y).is_integer() and int(y) % 2 == 1
                return -math.inf if (x < 0 and odd) else math.inf
            return math.inf
        except ValueError:
            if g is math.pow and a[0] == 0.0 and a[1] < 0.0:
                odd = float(a[1]).is_integer() and int(a[1]) % 2 == 1
                return math.copysign(math.inf, a[0]) if odd else math.inf
            return float("nan")
    return h


def _vec(g):
    return np.vectorize(_safe(g), otypes=[np.float64])


def _as_np(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else x


def patch_torch():
    for name, g in (("sin", math.sin), ("cos", math.cos), ("asin", math.asin), ("acos", math.acos), ("atan", math.atan), ("tan", math.tan),
                    ("log2", math.log2), ("log10", math.log10),
                    ("exp", math.exp), ("log", math.log), ("sqrt", math.sqrt)):
        f = _vec(g)
        setattr(torch, name, lambda x, *a, _f=f, **k: torch.from_numpy(np.asarray(_f(_as_np(x)), dtype=np.float64)))
    # glibc's hypot is not plain IEEE operations (an FMA kernel is picked at run time), and Python's math.hypot is a
    # different algorithm: call the real one
    libm = ctypes.CDLL("libm.so.6")
    libm.hypot.restype = ctypes.c_double
    libm.hypot.argtypes = [ctypes.c_double, ctypes.c_double]
    for name, g in (("atan2", math.atan2), ("pow", math.pow), ("hypot", libm.hypot)):
        f = _vec(g)
        setattr(torch, name, lambda x, y, _f=f: torch.from_numpy(np.asarray(_f(_as_np(x), _as_np(y)), dtype=np.float64)))
