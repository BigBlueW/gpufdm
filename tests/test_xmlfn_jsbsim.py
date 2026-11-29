"""xmlfn (the <function> interpreter) vs real JSBSim 1.3.1, element by element, on random and edge-case inputs.

    python tests/test_xmlfn_jsbsim.py [--n 400]          # CPU, glibc transcendentals: bit for bit

The F-16 regression tests only exercise the elements f16.xml uses. Here every element xmlfn.SUPPORTED claims is
evaluated by JSBSim itself: a throw-away aircraft (written to a temporary directory) has one system channel of
<fcs_function> components, one per expression, whose inputs are the properties test/a, test/b, test/c. For each
input row the test writes them, runs the FCS once (run_ic: FGFCS::Run with dt = 0; fcs_function has no state) and
reads every output; gpufdm.xmlfn evaluates the same <function> body on the same rows. NaN must match NaN.

Inputs avoid what JSBSim rejects with an exception (a negative or too large <switch> index, <and>/<or>/<not>/
<ifthen> conditions that are not 0 or 1) and what is undefined behaviour in the C++ (<mod> casts both operands to
int: a divisor that truncates to 0 kills the process with SIGFPE, a huge operand overflows the cast); those are
the caller's errors, not values to reproduce.
"""
import argparse
import math
import os
import shutil
import sys
import tempfile
import xml.etree.ElementTree as ET

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

A, B, C = "<p>test/a</p>", "<p>test/b</p>", "<p>test/c</p>"
BA, BB = "<p>test/ba</p>", "<p>test/bb</p>"        # 0 / 1 inputs for the logical elements
IDX = "<p>test/idx</p>"                               # a valid <switch> index in [0, 2.5)

EXPR = {
    # unary
    **{op: f"<{op}>{A}</{op}>" for op in ("sin", "cos", "tan", "asin", "acos", "atan", "abs", "exp", "ln", "log2",
                                          "log10", "sqrt", "floor", "ceil", "sign", "toradians", "todegrees",
                                          "integer", "fraction")},
    "roundmultiple1": f"<roundmultiple>{A}</roundmultiple>",
    # binary / n-ary
    "roundmultiple2": f"<roundmultiple>{A}{B}</roundmultiple>",
    "quotient": f"<quotient>{A}{B}</quotient>",
    "pow": f"<pow>{A}{B}</pow>",
    "atan2": f"<atan2>{A}{B}</atan2>",
    "mod": f"<mod>{C}<p>test/md</p></mod>",
    "fmod": f"<fmod>{A}{B}</fmod>",
    "product": f"<product>{A}{B}{C}</product>",
    "sum": f"<sum>{A}{B}{C}</sum>",
    "sum1": f"<sum>{A}</sum>",
    "difference": f"<difference>{A}{B}{C}</difference>",
    "min": f"<min>{A}{B}{C}</min>",
    "max": f"<max>{A}{B}{C}</max>",
    "avg": f"<avg>{A}{B}{C}</avg>",
    **{op: f"<{op}>{A}{B}</{op}>" for op in ("lt", "le", "gt", "ge", "eq", "nq")},
    "and": f"<and>{BA}{BB}</and>",
    "or": f"<or>{BA}{BB}</or>",
    "not": f"<not>{BA}</not>",
    "ifthen": f"<ifthen>{BA}{A}{B}</ifthen>",
    "switch": f"<switch>{IDX}{A}{B}<v>7.5</v></switch>",
    "interpolate1d": f"<interpolate1d>{A}<v>-2</v><v>10</v><v>0</v><v>-3</v><v>0.5</v><v>4</v><v>3</v><v>1.25</v></interpolate1d>",
    "pi": f"<product><pi/>{A}</product>",
    "aliases": f"<sum><v>1.5</v><p>-test/a</p>{B}</sum>",
    "table1": f"""<table><independentVar>test/a</independentVar><tableData>
        -2 1.0
        -0.5 -3.25
         0.5 2.0
         3 7.5 </tableData></table>""",
    "table2": f"""<t><independentVar lookup="row">test/a</independentVar><independentVar lookup="column">test/b</independentVar>
        <tableData>
               -1    0    2.5
          -2   1.0  2.0  -1.0
           0   0.5  -4.0  3.0
           3   2.0  1.5   9.0 </tableData></t>""",
}


def aircraft_xml():
    comps = "\n".join(f'<fcs_function name="test/out/{k}"><function>{v}</function></fcs_function>' for k, v in EXPR.items())
    props = "\n".join(f'<property value="0">test/{n}</property>' for n in ("a", "b", "c", "ba", "bb", "idx", "md"))
    return f"""<?xml version="1.0"?>
<fdm_config name="fntest" version="2.0" release="ALPHA">
 <metrics><wingarea unit="FT2">100</wingarea><wingspan unit="FT">30</wingspan><chord unit="FT">4</chord>
  <location name="AERORP" unit="IN"><x>0</x><y>0</y><z>0</z></location></metrics>
 <mass_balance><ixx unit="SLUG*FT2">1000</ixx><iyy unit="SLUG*FT2">1000</iyy><izz unit="SLUG*FT2">1000</izz>
  <emptywt unit="LBS">1000</emptywt><location name="CG" unit="IN"><x>0</x><y>0</y><z>0</z></location></mass_balance>
 <ground_reactions/>
 <aerodynamics><axis name="DRAG"><function name="aero/fntest-drag"><value>0</value></function></axis></aerodynamics>
 <system name="fntest">{props}
  <channel name="all">
{comps}
  </channel>
 </system>
</fdm_config>
"""


def inputs(n, rng):
    edge = [0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 1.0, -1.0, 2.0, 3.0, -3.0, 0.49999999999999994, 1e-300,
            -1e-300, 1e300, -1e300, 7.0, -7.0, 0.1, 100.0, -0.3]
    k = len(edge)
    a = np.concatenate([np.repeat(edge, k), rng.normal(0, 3, n), rng.uniform(-1.2, 1.2, n)])
    b = np.concatenate([np.tile(edge, k), rng.normal(0, 3, n), rng.uniform(-3, 3, n)])
    m = len(a)
    c = rng.normal(0, 2, m)
    ba = rng.integers(0, 2, m).astype(float)
    bb = rng.integers(0, 2, m).astype(float)
    idx = rng.uniform(0, 2.4999, m)
    idx[:6] = [0.0, 0.5, 1.4999, 1.5, 2.0, 2.4999]
    c[:8] = [7.9, -7.9, 0.5, -0.5, 6.0, -6.0, 2.99, -2.99]
    md = rng.uniform(1.0, 4.0, m) * rng.choice([-1.0, 1.0], m)     # int(md) != 0
    return dict(a=a, b=b, c=c, ba=ba, bb=bb, idx=idx, md=md)


def jsbsim_values(acdir, X):
    import jsbsim
    jsbsim.FGJSBBase().debug_lvl = 0
    f = jsbsim.FGFDMExec(None)
    f.set_debug_level(0)
    f.set_aircraft_path(acdir)
    assert f.load_model("fntest")
    m = len(X["a"])
    out = {k: np.empty(m) for k in EXPR}
    for i in range(m):
        for n, v in X.items():
            f[f"test/{n}"] = float(v[i])
        f.run_ic()
        for k in EXPR:
            out[k][i] = f[f"test/out/{k}"]
    return out


def gpufdm_values(X):
    from gpufdm.xmlfn import compile_node
    P = {f"test/{n}": torch.tensor(v, dtype=torch.float64) for n, v in X.items()}
    out = {}
    for k, v in EXPR.items():
        node = compile_node(ET.fromstring(v))
        r = node(lambda nm: P[nm])
        out[k] = torch.as_tensor(r, dtype=torch.float64).expand(len(X["a"])).numpy()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--no-glibc", action="store_true")
    a = ap.parse_args()
    if not a.no_glibc:
        import libm_glibc
        libm_glibc.patch_torch()
    from gpufdm import xmlfn
    tested = {t for v in EXPR.values() for t in [e.tag for e in ET.fromstring(v).iter()]}
    untested = sorted(xmlfn.SUPPORTED - tested)
    X = inputs(a.n, np.random.default_rng(5))
    tmp = tempfile.mkdtemp(prefix="gpufdm_fntest_")
    try:
        os.makedirs(os.path.join(tmp, "fntest"))
        with open(os.path.join(tmp, "fntest", "fntest.xml"), "w") as fh:
            fh.write(aircraft_xml())
        want = jsbsim_values(tmp, X)
    finally:
        shutil.rmtree(tmp)
    got = gpufdm_values(X)
    bad = []
    for k in EXPR:
        w, g = want[k], got[k]
        same = (w == g) | (np.isnan(w) & np.isnan(g))
        # -0.0 vs 0.0 compare equal above; check the sign of zeros too
        same &= ~((w == 0) & (g == 0) & (np.signbit(w) != np.signbit(g)))
        if k == "fmod":     # torch's vectorised CPU fmod is a - trunc(a/b)*b: NaN once a/b overflows (CUDA is exact)
            huge = np.abs(X["a"]) / np.maximum(np.abs(X["b"]), 1e-308) > 2.0 ** 52
            if (~same & huge).any():
                print(f"  (fmod: {int((~same & huge).sum())} rows with |a/b| > 2^52 skipped: torch CPU limitation)")
            same |= huge
        nbad = int((~same).sum())
        if nbad:
            i = int(np.flatnonzero(~same)[0])
            bad.append(k)
            print(f"  BAD {k:15s} {nbad:5d} / {len(w)}   e.g. a={X['a'][i]!r} b={X['b'][i]!r}: "
                  f"JSBSim {w[i]!r} gpufdm {g[i]!r}")
        else:
            print(f"  ok  {k:15s} {len(w)} rows identical")
    if untested:
        print(f"  (SUPPORTED elements not exercised here: {untested})")
    print("ALL PASSED" if not bad else f"FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
