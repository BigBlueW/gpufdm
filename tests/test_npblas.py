"""jsbmath.fma / np_dot3 / np_matmul3 / np_matvec3 vs a correctly rounded FMA (fractions) and vs numpy itself.

    python tests/test_npblas.py [--device cuda]

fma: 200 000 random triples over a wide exponent range plus cancellation-heavy cases (c ≈ −a·b), checked against
the exact rational result rounded once. numpy: 20 000 random 3-vectors / 3×3 matrices, flight-geometry-like
magnitudes (1e-3 … 1e4), np.dot, np.linalg.norm, A @ B and A @ v all bit for bit.
Negative control: the plain (a·b) + c must differ from numpy's dot somewhere.
Result (0925): all exact on CUDA and on CPU (CPU with glibc sqrt).
"""
import os
import sys
from fractions import Fraction

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpufdm import jsbmath as JM  # noqa: E402


def main():
    dev = sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cpu"
    if dev == "cpu":                     # torch's CPU float64 sqrt is not always correctly rounded (test_propagate)
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import libm_glibc
        libm_glibc.patch_torch()
    rng = np.random.default_rng(0)
    bad = []
    # fma against the exact result
    n = 200_000
    a = rng.normal(size=n) * 10.0 ** rng.uniform(-30, 30, n)
    b = rng.normal(size=n) * 10.0 ** rng.uniform(-30, 30, n)
    c = rng.normal(size=n) * 10.0 ** rng.uniform(-60, 60, n)
    k = n // 4
    c[:k] = -(a[:k] * b[:k]) * (1 + rng.normal(size=k) * 1e-12)          # heavy cancellation
    T = lambda x: torch.as_tensor(x, dtype=torch.float64, device=dev)     # noqa: E731
    got = JM.fma(T(a), T(b), T(c)).cpu().numpy()
    idx = rng.choice(n, 20_000, replace=False)
    idx = np.concatenate([idx, np.arange(2000)])                           # include cancellation cases
    want = np.array([float(Fraction(a[i]) * Fraction(b[i]) + Fraction(c[i])) for i in idx])
    nf = int((got[idx] != want).sum())
    print(f"fma vs exact (rational, rounded once): {nf} mismatches in {len(idx)}")
    if nf:
        bad.append("fma")
    # numpy
    m = 20_000
    X = rng.normal(size=(m, 3)) * 10.0 ** rng.uniform(-3, 4, (m, 3))
    Y = rng.normal(size=(m, 3)) * 10.0 ** rng.uniform(-3, 4, (m, 3))
    A = rng.normal(size=(m, 3, 3))
    B = rng.normal(size=(m, 3, 3))
    col = lambda Z: [T(Z[:, i]) for i in range(3)]                          # noqa: E731
    mat = lambda Z: [[T(Z[:, i, j]) for j in range(3)] for i in range(3)]   # noqa: E731
    d = JM.np_dot3(col(X), col(Y)).cpu().numpy()
    dn = np.array([np.dot(X[i], Y[i]) for i in range(m)])
    nr = torch.sqrt(JM.np_dot3(col(X), col(X))).cpu().numpy()
    nrn = np.array([np.linalg.norm(X[i]) for i in range(m)])
    mm = JM.np_matmul3(mat(A), mat(B))
    mm = np.stack([np.stack([mm[i][j].cpu().numpy() for j in range(3)], 1) for i in range(3)], 1)
    mmn = np.array([A[i] @ B[i] for i in range(m)])
    mv = np.stack([x.cpu().numpy() for x in JM.np_matvec3(mat(A), col(X))], 1)
    mvn = np.array([A[i] @ X[i] for i in range(m)])
    for name, g, w in (("np.dot", d, dn), ("np.linalg.norm", nr, nrn), ("A @ B", mm, mmn), ("A @ v", mv, mvn)):
        k = int((g != w).reshape(m, -1).any(1).sum())
        print(f"{name:15s}: {k} of {m} differ")
        if k:
            bad.append(name)
    plain = (X[:, 0] * Y[:, 0] + X[:, 1] * Y[:, 1]) + X[:, 2] * Y[:, 2]
    neg = int((plain != dn).sum())
    print(f"negative control, plain sum vs np.dot: {neg} differ")
    if neg == 0:
        bad.append("negative control")
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
