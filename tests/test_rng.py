"""gpufdm.rng against real JSBSim 1.3.1: a copy of the bundled ball aircraft gets one noisy <sensor> (absolute noise 1.0,
input 0) whose output is the next draw of the FDM's generator, once Gaussian and once uniform; every frame's value must
be table[k] bit for bit (RunIC runs the flight control twice before the first frame, so frame f is draw f + 2).

    python tests/test_rng.py [--frames 3000]
"""
import argparse
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3000)
    a = ap.parse_args()
    import jsbsim
    from gpufdm import rng
    src = os.path.join(os.path.dirname(jsbsim.__file__), "aircraft", "ball", "ball.xml")
    ok = True
    for dist, table in (("GAUSSIAN", rng.normal_table), ("UNIFORM", rng.uniform_table)):
        d = tempfile.mkdtemp()
        os.makedirs(os.path.join(d, "noisy"))
        xml = open(src).read().replace('<channel name="Pointing">',
              '<channel name="Pointing"><sensor name="fcs/noise"><input>fcs/elevator-cmd-norm</input>'
              f'<noise variation="ABSOLUTE" distribution="{dist}">1.0</noise></sensor>', 1).replace('name="ball"', 'name="noisy"')
        open(os.path.join(d, "noisy", "noisy.xml"), "w").write(xml)
        jsbsim.FGJSBBase().debug_lvl = 0
        f = jsbsim.FGFDMExec(None)
        f.set_debug_level(0)
        f.set_aircraft_path(d)
        assert f.load_model("noisy")
        f.set_dt(1 / 60)
        f["ic/h-sl-ft"] = 1000
        f["ic/vc-kts"] = 1
        f.run_ic()
        got = []
        for _ in range(a.frames):
            f.run()
            got.append(f["fcs/noise"])
        shutil.rmtree(d)
        ref = table(a.frames + 2)[2:]
        bad = int((np.array(got) != ref).sum())
        print(f"{dist}: {a.frames} frames, {bad} differ from the table")
        ok &= bad == 0
    print("ALL PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
