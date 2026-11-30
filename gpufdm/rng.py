"""JSBSim's random numbers (FGFDMExec's RandomNumberGenerator, seed 0): std::default_random_engine (libstdc++:
minstd_rand0, x := 16807 x mod 2^31-1, seed 0 -> state 1) feeding std::uniform_real_distribution(-1, 1) and
std::normal_distribution(0, 1) (libstdc++'s polar method: two canonical doubles per attempt, rejection, the second
value of an accepted pair kept for the next call).

Every JSBSim instance starts from the same seed, so every instance draws the same sequence; this module precomputes
that sequence (vectorised: the engine's n-th output is 16807^n mod m, no recurrence). A consumer that is the only user
of the generator reads draw k as table[k]. Checked bit for bit against real JSBSim sensors by tests/test_rng.py.
"""
import math

import numpy as np

_M = 2147483647
_A = 16807
_R = 2147483646.0             # max - min + 1 of minstd_rand0


def _engine(n):
    """The first n outputs of minstd_rand0(seed 0): a^1 .. a^n mod m (int64 fits: m * a < 2^46, m * m < 2^62)."""
    out = np.empty(n, dtype=np.int64)
    out[0] = _A
    size = 1
    while size < n:                              # out[size + i] = out[i] * a^size
        take = min(size, n - size)
        out[size:size + take] = (out[:take] * pow(_A, size, _M)) % _M
        size += take
    return out


def _canonical(e1, e2):
    """generate_canonical<double, 53>: sum = (e1 - 1) + (e2 - 1) * r, over r^2 (two engine outputs per double)."""
    ssum = (e1 - 1).astype(np.float64)
    ssum = ssum + (e2 - 1).astype(np.float64) * _R
    ret = ssum / (_R * _R)
    return np.where(ret >= 1.0, np.nextafter(1.0, 0.0), ret)


def uniform_table(n):
    """Draws of uniform_real_distribution(-1, 1): canonical * 2 + -1."""
    e = _engine(2 * n)
    return _canonical(e[0::2], e[1::2]) * 2.0 + -1.0


def normal_table(n):
    """Draws of normal_distribution(0, 1): per accepted attempt y * mult, then the saved x * mult."""
    att = int(n / 2 / (math.pi / 4) * 1.05) + 64
    while True:
        e = _engine(4 * att)
        u = _canonical(e[0::2], e[1::2])
        x = 2.0 * u[0::2] - 1.0
        y = 2.0 * u[1::2] - 1.0
        r2 = x * x + y * y
        ok = ~((r2 > 1.0) | (r2 == 0.0))
        if 2 * int(ok.sum()) >= n:
            break
        att *= 2
    x, y, r2 = x[ok], y[ok], r2[ok]
    glog = np.array([math.log(v) for v in r2])               # glibc's log (numpy's may be SVML)
    mult = np.sqrt(-2 * glog / r2)
    out = np.empty(2 * len(x))
    out[0::2] = y * mult
    out[1::2] = x * mult
    return out[:n]


TABLE_SIZE = 1 << 20          # draws per table; draw k >= TABLE_SIZE wraps (4.9 hours of simulated time at 60 Hz per row)
_TABLES = {}


def draw(gaussian, idx):
    """Draw number idx (a long tensor, one per batch row) of the sequence every JSBSim instance starts with."""
    import torch
    key = (gaussian, idx.device)
    t = _TABLES.get(key)
    if t is None:
        t = _TABLES[key] = torch.as_tensor((normal_table if gaussian else uniform_table)(TABLE_SIZE), device=idx.device)
    return t[idx % TABLE_SIZE]
