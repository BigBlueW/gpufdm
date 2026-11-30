"""FGKinemat in gpufdm/fcs.py (the optimised pass count, interval search and constants) against the plain port of the C++
loop (Component._kinematic_ref, len(detents) + 1 passes, linear scan): random detents, times (zero, positive), time steps,
inputs and outputs (inside and outside the detent range, exactly on a detent, NaN), float64 on the CPU: bit for bit.

    python tests/test_kinematic.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from xml.etree import ElementTree as ET  # noqa: E402

from gpufdm import fcs as F  # noqa: E402


def make(det, tim, scale):
    xml = "<kinematic name='k'><input>fcs/x</input><traverse>" + "".join(
        f"<setting><position>{p!r}</position><time>{t!r}</time></setting>" for p, t in zip(det, tim)) + "</traverse>"
    if not scale:
        xml += "<noscale/>"
    xml += "</kinematic>"
    return F.Component(ET.fromstring(xml), 1.0 / 120.0)


def main():
    g = torch.Generator().manual_seed(5)
    bad = 0
    total = 0
    for trial in range(400):
        n = int(torch.randint(2, 9, (1,), generator=g))
        det = sorted(float(v) for v in (torch.rand(n, generator=g) * 20 - 10))
        if trial % 7 == 0:
            det[1] = det[0]                                    # a zero-width interval
        tim = [float(v) if torch.rand(1, generator=g) > 0.2 else 0.0 for v in torch.rand(n, generator=g) * 3]
        c = make(det, tim, scale=trial % 3 != 0)
        for dt in (1.0 / 120.0, 1.0 / 60.0, 0.5, 2.0, 0.0):
            m = 512
            lo, hi = det[0] - 2, det[-1] + 2
            x = lo + (hi - lo) * torch.rand(m, generator=g, dtype=torch.float64)
            out = lo + (hi - lo) * torch.rand(m, generator=g, dtype=torch.float64)
            out[:8] = torch.tensor(det[:1] * 4 + det[-1:] * 4, dtype=torch.float64)[:8]       # exactly on a detent
            out[8:8 + min(n, 8)] = torch.tensor(det[:8], dtype=torch.float64)[:min(n, 8)]
            x[16:24] = out[16:24] + torch.tensor([0, 1e-17, -1e-17, 1e-12, 0, 0, 0, 0], dtype=torch.float64)
            out[30], x[31] = float("nan"), float("nan")
            P = {"fcs/x": x.clone(), "fcs/k": out.clone()}
            xs = x * det[-1] if c.scale else x
            xs = torch.clamp(xs, det[0], det[-1])
            ref = c._kinematic_ref(P, dt, xs, out)
            got = c._kinematic(P, dt)
            same = (ref == got) | (torch.isnan(ref) & torch.isnan(got))
            total += 1
            if not bool(same.all()):
                bad += 1
                j = int(torch.nonzero(~same)[0])
                if bad <= 5:
                    print(f"DIFF n={n} dt={dt} det={det} tim={tim} x={float(xs[j])!r} out={float(out[j])!r} "
                          f"ref={float(ref[j])!r} got={float(got[j])!r}")
    print(f"{total} cases, {bad} differ")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
