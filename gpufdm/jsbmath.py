"""JSBSim's small linear-algebra types, batched, with the same operation order as the C++ (so results match bit for
bit wherever libm agrees). Representation: a vector is a list of 3 tensors, a matrix a list of 3 rows of 3 tensors
(M[i][j] == FGMatrix33(i+1, j+1)), a quaternion a list of 4 tensors (q[0] is the scalar part).

Ports of math/FGColumnVector3, FGMatrix33, FGQuaternion and FGLocation (only what FGPropagate / FGAccelerations /
FGInertial use). Constructors like FGMatrix33{a, b, c, ...} take rows; Transposed() swaps.
"""
import math

import torch


def rdiv(s, t):
    """s / t for a Python scalar s. torch evaluates `scalar / tensor` as t.reciprocal() * s — two roundings, 1 ulp off
    the C++ division in ~1/4 of cases; dividing two tensors is a single IEEE division. (s = ±1 is exact either way.)"""
    return torch.full_like(t, s) / t


def div(t, s):
    """t / s for a Python scalar (or CPU 0-dim tensor) s. On CUDA, `tensor / scalar` is evaluated as t * (1/s), with
    the same double rounding as rdiv (CPU divides properly); a tensor divisor gives one IEEE division everywhere."""
    if not torch.is_tensor(t):
        return t / s
    return t / torch.full_like(t, float(s))


# ---- FGColumnVector3 ----
def add(a, b):
    return [a[0] + b[0], a[1] + b[1], a[2] + b[2]]


def sub(a, b):
    return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]


def smul(s, v):
    """scalar * vector (and vector * scalar: FGColumnVector3::operator* multiplies scalar*data)."""
    return [s * v[0], s * v[1], s * v[2]]


def sdiv(v, s):
    """FGColumnVector3::operator/(s) == operator*(1.0/s)."""
    r = 1.0 / s
    return [r * v[0], r * v[1], r * v[2]]


def cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def mag(v):
    return torch.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def normalize(v):
    m = mag(v)
    r = 1.0 / m
    return [torch.where(m != 0.0, r * x, x) for x in v]


# ---- FGMatrix33 ----
def mv(M, v):
    """FGMatrix33 * FGColumnVector3: tmp_i = v1*M_i1; tmp_i += v2*M_i2; tmp_i += v3*M_i3."""
    return [(v[0] * M[i][0] + v[1] * M[i][1]) + v[2] * M[i][2] for i in range(3)]


def mm(A, B):
    """FGMatrix33 * FGMatrix33: P_ij = A_i1 B_1j + A_i2 B_2j + A_i3 B_3j (left to right)."""
    return [[A[i][0] * B[0][j] + A[i][1] * B[1][j] + A[i][2] * B[2][j] for j in range(3)] for i in range(3)]


def tr(M):
    return [[M[j][i] for j in range(3)] for i in range(3)]


def euler(M):
    """FGMatrix33::GetEuler → [phi, theta, psi] (psi in [0, 2π))."""
    d6 = M[0][2]
    lock_hi, lock_lo = d6 <= -1.0, d6 >= 1.0
    lock = lock_hi | lock_lo
    th = torch.asin((-d6).clamp(-1.0, 1.0))
    th = torch.where(lock_hi, torch.full_like(th, 0.5 * math.pi), th)
    th = torch.where(lock_lo, torch.full_like(th, -0.5 * math.pi), th)
    phi = torch.where(lock, torch.atan2(-M[2][1], M[1][1]), torch.atan2(M[1][2], M[2][2]))
    psi = torch.atan2(M[0][1], M[0][0])
    psi = torch.where(psi < 0.0, psi + 2 * math.pi, psi)
    psi = torch.where(lock, torch.zeros_like(psi), psi)
    return [phi, th, psi]


def mat_to_quat(M):
    """FGMatrix33::GetQuaternion (largest-component branch, no normalisation)."""
    d0, d4, d8 = M[0][0], M[1][1], M[2][2]
    d1, d2, d3, d5, d6, d7 = M[1][0], M[2][0], M[0][1], M[2][1], M[0][2], M[1][2]
    t = [1.0 + d0 + d4 + d8, 1.0 + d0 - d4 - d8, 1.0 - d0 + d4 - d8, 1.0 - d0 - d4 + d8]
    idx = torch.zeros_like(d0, dtype=torch.long)
    best = t[0]
    for i in range(1, 4):
        better = t[i] > best
        idx = torch.where(better, torch.full_like(idx, i), idx)
        best = torch.where(better, t[i], best)
    s = [0.50 * torch.sqrt(x.clamp_min(0.0)) for x in t]
    c0 = [s[0], 0.25 * (d7 - d5) / s[0], 0.25 * (d2 - d6) / s[0], 0.25 * (d3 - d1) / s[0]]
    c1 = [0.25 * (d7 - d5) / s[1], s[1], 0.25 * (d3 + d1) / s[1], 0.25 * (d2 + d6) / s[1]]
    c2 = [0.25 * (d2 - d6) / s[2], 0.25 * (d3 + d1) / s[2], s[2], 0.25 * (d7 + d5) / s[2]]
    c3 = [0.25 * (d3 - d1) / s[3], 0.25 * (d6 + d2) / s[3], 0.25 * (d7 + d5) / s[3], s[3]]
    return [torch.where(idx == 0, c0[k], torch.where(idx == 1, c1[k], torch.where(idx == 2, c2[k], c3[k])))
            for k in range(4)]


# ---- FGQuaternion ----
def quat_T(q):
    """FGQuaternion::GetT (ComputeDerivedUnconditional): the rotation matrix of q."""
    q0, q1, q2, q3 = q
    q0q0, q1q1, q2q2, q3q3 = q0 * q0, q1 * q1, q2 * q2, q3 * q3
    q0q1, q0q2, q0q3 = q0 * q1, q0 * q2, q0 * q3
    q1q2, q1q3, q2q3 = q1 * q2, q1 * q3, q2 * q3
    return [[q0q0 + q1q1 - q2q2 - q3q3, 2.0 * (q1q2 + q0q3), 2.0 * (q1q3 - q0q2)],
            [2.0 * (q1q2 - q0q3), q0q0 - q1q1 + q2q2 - q3q3, 2.0 * (q2q3 + q0q1)],
            [2.0 * (q1q3 + q0q2), 2.0 * (q2q3 - q0q1), q0q0 - q1q1 - q2q2 + q3q3]]


def quat_qdot(q, pqr):
    """FGQuaternion::GetQDot."""
    P, Q, R = pqr
    return [-0.5 * (q[1] * P + q[2] * Q + q[3] * R),
            0.5 * (q[0] * P - q[3] * Q + q[2] * R),
            0.5 * (q[3] * P + q[0] * Q - q[1] * R),
            0.5 * (-q[2] * P + q[1] * Q + q[0] * R)]


def quat_normalize(q):
    """FGQuaternion::Normalize: untouched if |q| == 0 or ||q| − 1| < 1e-10, else q · (1/|q|)."""
    norm = torch.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3])
    keep = (norm == 0.0) | ((norm - 1.000).abs() < 1e-10)
    r = 1.0 / norm
    return [torch.where(keep, x, x * r) for x in q]


def quat_mul(a, b):
    """FGQuaternion::operator*= (a *= b)."""
    return [a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]]


def sign(x):
    return torch.where(x >= 0.0, torch.ones_like(x), -torch.ones_like(x))


# ---- FGLocation (ellipse set) ----
class Ellipse:
    """FGLocation::SetEllipse(a, b)."""

    def __init__(self, a, b):
        self.a = a
        self.ec = b / a
        self.ec2 = self.ec * self.ec
        self.e2 = 1.0 - self.ec2
        self.c = a * self.e2


def location(ecef, E):
    """FGLocation::ComputeDerivedUnconditional for an ECEF position (ft), ellipse set.
    Returns dict: radius, lon, lat (geocentric), geod_lat, geod_alt, Tec2l, Tl2ec."""
    x, y, z = ecef
    radius = mag(ecef)
    rxy = torch.sqrt(x * x + y * y)
    sinLon, cosLon = y / rxy, x / rxy
    lon = torch.atan2(y, x)
    lat = torch.atan2(z, rxy)
    s0 = z.abs()
    zc = E.ec * s0
    c0 = E.ec * rxy
    c02 = c0 * c0
    s02 = s0 * s0
    a02 = c02 + s02
    a0 = torch.sqrt(a02)
    a03 = a02 * a0
    s1 = zc * a03 + E.c * s02 * s0
    c1 = rxy * a03 - E.c * c02 * c0
    cs0c0 = E.c * c0 * s0
    b0 = 1.5 * cs0c0 * ((rxy * s0 - zc * c0) * a0 - cs0c0)
    s1 = s1 * a03 - b0 * s0
    cc = E.ec * (c1 * a03 - b0 * c0)
    geod_lat = sign(z) * torch.atan(s1 / cc)
    s12 = s1 * s1
    cc2 = cc * cc
    norm = torch.sqrt(s12 + cc2)
    cosLat = cc / norm
    sinLat = sign(z) * s1 / norm
    geod_alt = (rxy * cc + s0 * s1 - E.a * torch.sqrt(E.ec2 * s12 + cc2)) / norm
    zero = torch.zeros_like(x)
    Tec2l = [[-cosLon * sinLat, -sinLon * sinLat, cosLat],
             [-sinLon, cosLon, zero],
             [-cosLon * cosLat, -sinLon * cosLat, -sinLat]]
    return dict(radius=radius, lon=lon, lat=lat, geod_lat=geod_lat, geod_alt=geod_alt, Tec2l=Tec2l, Tl2ec=tr(Tec2l))


def sea_level_radius(lat, E):
    """FGLocation::GetSeaLevelRadius (geocentric latitude)."""
    cosLat = torch.cos(lat)
    return rdiv(E.a * E.ec, torch.sqrt(1.0 - E.e2 * cosLat * cosLat))


# ---- numpy / OpenBLAS summation order (for callers whose CPU reference does its 3-vector geometry with numpy) ----
# OpenBLAS (Haswell kernels, what numpy ships) contracts its inner loops into FMAs. Measured on this numpy (1.26,
# openblas64 0.3.23), 3-element operands, exact on every sample:
#   np.dot(x, y) = np.linalg.norm(x)**2 route: fma(x2, y2, fma(x1, y1, x0*y0))     (norm = sqrt(dot(x, x)))
#   A @ B (3×3 · 3×3):                          each entry the same chain over k = 0, 1, 2
#   A @ v (C-contiguous 3×3 · 3):               fma(a2, v2, fma(a0, v0, a1*v1))
# torch has no fused multiply-add op, so fma() below emulates a correctly rounded one exactly (tests/test_npblas.py).

def two_sum(a, b):
    s = a + b
    bb = s - a
    return s, (a - (s - bb)) + (b - bb)


def _split(a):
    c = 134217729.0 * a                      # 2**27 + 1 (Dekker)
    hi = c - (c - a)
    return hi, a - hi


def two_prod(a, b):
    p = a * b
    ah, al = _split(a)
    bh, bl = _split(b)
    return p, (((ah * bh - p) + ah * bl) + al * bh) + al * bl


def fma(a, b, c):
    """round(a·b + c) with one rounding, float64 tensors (Boldo & Melquiond 2008, emulation via rounding to odd:
    (uh, ul) = a·b exactly, (th, tl) = c + uh exactly, v = RO(tl + ul), result = RN(th + v)). Finite, non-overflowing
    inputs whose partial products do not underflow — true for flight geometry."""
    uh, ul = two_prod(a, b)
    th, tl = two_sum(c, uh)
    s, e = two_sum(tl, ul)
    odd = (s.view(torch.int64) & 1) == 1
    toward = torch.where(e > 0, torch.full_like(s, float("inf")), torch.full_like(s, float("-inf")))
    v = torch.where((e == 0) | odd, s, torch.nextafter(s, toward))
    return th + v


def np_dot3(x, y):
    """np.dot of two 3-vectors (lists of 3 tensors)."""
    return fma(x[2], y[2], fma(x[1], y[1], x[0] * y[0]))


def np_matmul3(A, B):
    """A @ B for 3×3 matrices (lists of rows of tensors)."""
    return [[fma(A[i][2], B[2][j], fma(A[i][1], B[1][j], A[i][0] * B[0][j])) for j in range(3)] for i in range(3)]


def np_matvec3(A, v):
    """A @ v, A a C-contiguous 3×3 (list of rows of tensors), v a 3-vector."""
    return [fma(A[i][2], v[2], fma(A[i][0], v[0], A[i][1] * v[1])) for i in range(3)]
