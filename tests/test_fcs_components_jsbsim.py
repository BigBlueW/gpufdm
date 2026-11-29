"""fcs.py components vs real JSBSim 1.3.1, frame by frame, on a throw-away aircraft.

    python tests/test_fcs_components_jsbsim.py [--frames 600] [--rows 8]   # CPU, glibc transcendentals: bit for bit

Every component type fcs.SUPPORTED claims, with its options (clipto incl. cyclic, delay, pid integrator types,
trigger, pvdot, filter coefficients from properties, actuator lag / rate limits / deadband / hysteresis / bias,
sensor lag / drift / gain / bias / quantization, distributor modes), sits in a <system> of a minimal aircraft,
plus one channel with execrate="3" and one switched by an execute property. Inputs test/a ... are random
piecewise-constant signals (held 0.1–0.5 s, sometimes ramps). Each row is one JSBSim instance; gpufdm runs all rows
as one batch: run_ic (two FCS passes at dt = 0), then run() per frame. Every component output must be identical,
every frame.
"""
import argparse
import os
import shutil
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

INPUTS = ("a", "b", "c", "d", "on", "trig", "k", "ang")

COMPONENTS = """
  <pure_gain name="test/pure"><input>test/a</input><gain>2.5</gain><clipto><min>-1.5</min><max>test/c</max></clipto></pure_gain>
  <pure_gain name="test/pure-prop"><input>-test/a</input><gain>test/b</gain></pure_gain>
  <scheduled_gain name="test/sched"><input>test/a</input><table><independentVar>test/b</independentVar>
    <tableData> -1 0.5
                 0 1.0
                 2 -3.0 </tableData></table><gain>0.7</gain></scheduled_gain>
  <aerosurface_scale name="test/scale"><input>test/a</input><domain><min>-2</min><max>3</max></domain>
    <range><min>-0.3</min><max>0.6</max></range></aerosurface_scale>
  <aerosurface_scale name="test/scale-nzc"><input>test/a</input><zero_centered>0</zero_centered>
    <domain><min>-2</min><max>3</max></domain><range><min>-0.3</min><max>0.6</max></range><gain>1.5</gain></aerosurface_scale>
  <summer name="test/sum"><input>test/a</input><input>-test/b</input><input>test/c</input><bias>0.25</bias>
    <clipto type="cyclic"><min>-1</min><max>2</max></clipto></summer>
  <switch name="test/switch"><default value="-test/c"/>
    <test logic="OR" value="1.5">test/a gt 0.5
      <test logic="AND">test/b lt 0
        test/c ge test/d</test></test>
    <test value="test/b">test/a LE -0.2</test>
    <delay type="frames">3</delay></switch>
  <switch name="test/switch-t"><default value="0"/><test value="1">test/a gt 0</test><delay>0.05</delay></switch>
  <kinematic name="test/kin"><input>test/k</input><traverse>
    <setting><position>0</position><time>0</time></setting>
    <setting><position>10</position><time>1.5</time></setting>
    <setting><position>25</position><time>2</time></setting></traverse></kinematic>
  <pid name="test/pid-ab2"><input>test/a</input><kp>0.8</kp><ki>2.0</ki><kd>0.05</kd><trigger>test/trig</trigger></pid>
  <pid name="test/pid-rect" type="standard"><input>test/a</input><kp>test/b</kp><ki type="rect">1.5</ki><kd>0.01</kd></pid>
  <pid name="test/pid-trap"><input>test/a</input><ki type="trap">3.0</ki><pvdot>test/d</pvdot><kd>0.2</kd></pid>
  <pid name="test/pid-ab3"><input>test/a</input><kp>1</kp><ki type="ab3">0.5</ki><clipto><min>-2</min><max>2</max></clipto></pid>
  <integrator name="test/integ"><input>test/b</input><c1>1.25</c1><trigger>test/trig</trigger></integrator>
  <lag_filter name="test/lag"><input>test/a</input><c1>4.0</c1></lag_filter>
  <lag_filter name="test/lag-dyn"><input>test/a</input><c1>test/k</c1><clipto><min>-1</min><max>1</max></clipto></lag_filter>
  <lead_lag_filter name="test/leadlag"><input>test/a</input><c1>0.5</c1><c2>2</c2><c3>0.2</c3><c4>3</c4></lead_lag_filter>
  <washout_filter name="test/washout"><input>test/a</input><c1>1.5</c1></washout_filter>
  <second_order_filter name="test/order2"><input>test/a</input><c1>1</c1><c2>0.3</c2><c3>9</c3><c4>1</c4><c5>2.4</c5><c6>9</c6></second_order_filter>
  <deadband name="test/dead"><input>test/a</input><width>0.6</width><gain>2</gain></deadband>
  <deadband name="test/dead-prop"><input>test/a</input><width>test/c</width></deadband>
  <actuator name="test/act"><input>test/a</input><lag>8</lag><rate_limit>2.0</rate_limit><deadband_width>0.05</deadband_width>
    <hysteresis_width>0.04</hysteresis_width><bias>0.01</bias><delay type="frames">2</delay>
    <clipto><min>-1</min><max>1</max></clipto></actuator>
  <actuator name="test/act2"><input>test/b</input><rate_limit sense="incr">test/k</rate_limit><rate_limit sense="decr">1.5</rate_limit></actuator>
  <actuator name="test/act3"><input>test/a</input><lag>test/k</lag></actuator>
  <sensor name="test/sensor"><input>test/a</input><lag>5</lag><drift_rate>0.01</drift_rate><gain>1.1</gain><bias>-0.02</bias>
    <delay type="frames">2</delay><quantization><bits>6</bits><min>-0.9</min><max>0.9</max></quantization>
    <clipto><min>-1.5</min><max>1.5</max></clipto></sensor>
  <sensor name="test/sensor-plain"><input>test/b</input></sensor>
  <angle name="test/angle" unit="DEG"><source_angle unit="DEG">test/ang</source_angle><target_angle>test/d</target_angle></angle>
  <fcs_function name="test/fn"><input>test/b</input><function><product><p>test/a</p><v>2</v></product></function>
    <clipto><min>-3</min><max>3</max></clipto><output>test/fn-out</output></fcs_function>
  <distributor name="test/dist-ex" type="exclusive">
    <case><test>test/a gt 0</test><property value="1">test/dx1</property><property value="test/b">test/dx2</property></case>
    <case><test>test/b gt 0</test><property value="2">test/dx1</property></case>
    <case><property value="-test/c">test/dx3</property></case></distributor>
  <distributor name="test/dist-in" type="inclusive">
    <case><test>test/a gt 0</test><property value="1">test/di1</property></case>
    <case><test>test/b gt 0</test><property value="2">test/di1</property></case></distributor>
"""
RATE = """
  <channel name="slow" execrate="3">
   <lag_filter name="test/slow-lag"><input>test/a</input><c1>2</c1></lag_filter>
   <pid name="test/slow-pid"><input>test/a</input><kp>1</kp><ki>1</ki><kd>0.1</kd></pid>
   <kinematic name="test/slow-kin"><input>test/k</input><traverse>
    <setting><position>0</position><time>0</time></setting><setting><position>10</position><time>1</time></setting></traverse></kinematic>
  </channel>
  <channel name="gated" execute="test/on">
   <lag_filter name="test/gated-lag"><input>test/a</input><c1>3</c1></lag_filter>
   <summer name="test/gated-sum"><input>test/a</input><input>test/b</input></summer>
   <actuator name="test/gated-act"><input>test/a</input><rate_limit>1</rate_limit></actuator>
  </channel>
"""


def aircraft_xml():
    props = "\n".join(f'<property value="0">test/{n}</property>' for n in INPUTS)
    outs = "\n".join(f'<property value="0">test/{n}</property>' for n in ("dx1", "dx2", "dx3", "di1"))
    return f"""<?xml version="1.0"?>
<fdm_config name="fcstest" version="2.0" release="ALPHA">
 <metrics><wingarea unit="FT2">100</wingarea><wingspan unit="FT">30</wingspan><chord unit="FT">4</chord>
  <location name="AERORP" unit="IN"><x>0</x><y>0</y><z>0</z></location></metrics>
 <mass_balance><ixx unit="SLUG*FT2">1000</ixx><iyy unit="SLUG*FT2">1000</iyy><izz unit="SLUG*FT2">1000</izz>
  <emptywt unit="LBS">1000</emptywt><location name="CG" unit="IN"><x>0</x><y>0</y><z>0</z></location></mass_balance>
 <ground_reactions/>
 <aerodynamics><axis name="DRAG"><function name="aero/fcstest-drag"><value>0</value></function></axis></aerodynamics>
 <system name="fcstest">{props}{outs}
  <channel name="all">{COMPONENTS}</channel>{RATE}
 </system>
</fdm_config>
"""


def signals(frames, rows, rng):
    S = {n: np.zeros((frames + 1, rows)) for n in INPUTS}
    for j in range(rows):
        k = 0
        while k <= frames:
            h = int(rng.integers(6, 30))
            ramp = rng.random() < 0.3
            for n in INPUTS:
                if n == "on":
                    v = float(rng.random() < 0.6)
                elif n == "trig":
                    v = float(rng.choice([0.0, 0.0, 1.0, -1.0]))
                elif n == "k":
                    v = float(rng.uniform(0.5, 1.0))
                elif n == "ang":
                    v = float(rng.uniform(-360, 360))
                else:
                    v = float(rng.normal(0, 1)) if rng.random() < 0.9 else 0.0
                end = min(k + h, frames + 1)
                if ramp and n in ("a", "b"):
                    S[n][k:end, j] = v * np.linspace(0, 1, end - k)
                else:
                    S[n][k:end, j] = v
            k += h
    return S


def run(a, fcs_dt):
    import jsbsim

    from gpufdm import fcs as FCSmod
    from gpufdm.model import Aircraft
    S = signals(a.frames, a.rows, np.random.default_rng(7))
    tmp = tempfile.mkdtemp(prefix="gpufdm_fcstest_")
    try:
        os.makedirs(os.path.join(tmp, "fcstest"))
        with open(os.path.join(tmp, "fcstest", "fcstest.xml"), "w") as fh:
            fh.write(aircraft_xml())
        ac = Aircraft("fcstest", path=tmp)
        fcs = FCSmod.FCS(ac, dt=fcs_dt)
        used = {c.type for c in fcs.components}
        missing = sorted(FCSmod.SUPPORTED - used)
        jsb = []
        for _ in range(a.rows):
            jsbsim.FGJSBBase().debug_lvl = 0
            f = jsbsim.FGFDMExec(None)
            f.set_debug_level(0)
            f.set_aircraft_path(tmp)
            assert f.load_model("fcstest")
            f.set_dt(1.0 / 60.0)
            jsb.append(f)
    finally:
        shutil.rmtree(tmp)
    outs = sorted({w for ch in fcs.channels for w in ch.writes()})
    names = sorted(set(outs) | {f"test/{n}" for n in INPUTS})
    P = {n: torch.tensor([f[n] for f in jsb], dtype=torch.float64) for n in names}
    P["simulation/sim-time-sec"] = torch.zeros(a.rows, dtype=torch.float64)
    fcs.reset(P["test/a"])

    def set_inputs(k):
        for n in INPUTS:
            P[f"test/{n}"] = torch.tensor(S[n][k], dtype=torch.float64)
            for j, f in enumerate(jsb):
                f[f"test/{n}"] = float(S[n][k, j])

    def check(k):
        for n in outs:
            w = torch.tensor([f[n] for f in jsb], dtype=torch.float64)
            g = P[n]
            same = (w == g) | (torch.isnan(w) & torch.isnan(g))
            if not bool(same.all()):
                j = int(torch.nonzero(~same)[0])
                return f"frame {k}: {n} row {j}: JSBSim {float(w[j])!r} gpufdm {float(g[j])!r}"
        return None

    set_inputs(0)
    for f in jsb:
        f.run_ic()
    fcs.step(P, 0.0)
    fcs.step(P, 0.0)
    bad = check(0)
    k = 0
    while bad is None and k < a.frames:
        k += 1
        set_inputs(k)
        for f in jsb:
            f.run()
        fcs.step(P, 1.0 / 60.0)
        bad = check(k)
    return bad, f"{len(fcs.components)} components ({len(used)} types), {len(outs)} output properties", missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--rows", type=int, default=8)
    ap.add_argument("--no-glibc", action="store_true")
    ap.add_argument("--probe", default=None, help="write the branch outcomes seen (tools/branch_coverage.py) here")
    a = ap.parse_args()
    if a.probe:
        from gpufdm import probe
        probe.ON = True
    if not a.no_glibc:
        import libm_glibc
        libm_glibc.patch_torch()
    from gpufdm.fcs import JSBSIM_DEFAULT_DT
    bad, what, missing = run(a, JSBSIM_DEFAULT_DT)
    print(f"{what}, {a.rows} rows, {a.frames} frames: {'identical' if bad is None else bad}")
    if missing:
        print(f"  (SUPPORTED types not exercised: {missing})")
    if a.probe:
        import json
        json.dump({k: sorted(v) for k, v in probe.SEEN.items()}, open(a.probe, "w"))
        probe.ON = False
    neg, _, _ = run(a, 1.0 / 60.0)
    print(f"negative control (component dt 1/60 instead of the load-time 1/120): "
          f"{'NOT caught' if neg is None else 'caught: ' + neg}")
    ok = bad is None and neg is not None
    print("ALL PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
