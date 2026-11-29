"""Which JSBSim aircraft gpufdm can load, and what each one is missing.

    python tools/coverage.py                  # every aircraft in the installed jsbsim package
    python tools/coverage.py f15 c172p        # only these
    python tools/coverage.py --jsbsim         # also: does JSBSim 1.3.1 itself load it (and fly 1 s in the air)?

Static scan of the files exactly as JSBSim loads them (gpufdm.model.Aircraft: every file= include resolved), against
what the port implements: XML function elements (xmlfn.SUPPORTED), FCS / system components (fcs.SUPPORTED),
engine and thruster types (propulsion.ENGINES / THRUSTERS), aerodynamic axes, and the models the port does not
have at all (ground reactions are never ported: gpufdm flies in the air only; buoyant / external forces).
Then it builds gpufdm's FDM for the aircraft and reports the first error, which catches what the scan does not
look at (options inside a supported element). "ok" means it constructs, not that it matches JSBSim: that is
tools/vs_jsbsim.py's job.
"""
import argparse
import collections
import os
import sys
import traceback

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gpufdm import fcs as FCS  # noqa: E402
from gpufdm import xmlfn  # noqa: E402
from gpufdm.model import Aircraft, list_aircraft  # noqa: E402

AXES_OK = {"LIFT", "DRAG", "SIDE", "ROLL", "PITCH", "YAW"}
FN_SKIP = {"function", "description", "independentVar", "tableData"}


def _engines_ok():
    try:
        from gpufdm import propulsion
        return getattr(propulsion, "ENGINES", {"turbine_engine"}), getattr(propulsion, "THRUSTERS", {"direct"})
    except Exception:
        return {"turbine_engine"}, {"direct"}


def scan(name):
    """{category: set(item)} of what the port does not implement, for one aircraft."""
    ac = Aircraft(name)
    r = ac.root
    eng_ok, thr_ok = _engines_ok()
    miss = collections.defaultdict(set)
    docs = [r] + [e["doc"] for e in ac.engines if e["doc"] is not None]
    for d in docs:
        for fn in d.iter("function"):
            for e in fn.iter():
                if e.tag not in FN_SKIP and e.tag not in xmlfn.SUPPORTED:
                    miss["function"].add(e.tag)
    for sysel in ac.systems:
        for ch in sysel.iter("channel"):
            for c in ch:
                if isinstance(c.tag, str) and c.tag != "description" and c.tag not in FCS.SUPPORTED:
                    miss["fcs"].add(c.tag)
    for e in ac.engines:
        t = e["doc"].tag if e["doc"] is not None else "?"
        if t not in eng_ok:
            miss["engine"].add(t)
        tt = e["thruster_doc"].tag if e["thruster_doc"] is not None else "?"
        if tt not in thr_ok:
            miss["thruster"].add(tt)
    aero = r.find("aerodynamics")
    if aero is not None:
        for ax in aero.findall("axis"):
            if ax.get("name") not in AXES_OK:
                miss["aero-axis"].add(ax.get("name"))
    for tag in ("buoyant_forces", "external_reactions"):
        el = r.find(tag)
        if el is not None and len(el):
            miss["model"].add(tag)
    return dict(miss)


def try_build(name):
    """Construct gpufdm's FDM for the aircraft; None on success, else the first error (one line)."""
    try:
        from gpufdm.fdm import FDM
        try:
            FDM("cpu", aircraft=name)
        except TypeError as e:
            if "aircraft" in str(e):
                return "FDM has no aircraft argument (F-16 only)"
            raise
        return None
    except Exception as e:                      # noqa: BLE001 - the point is to report any failure
        tb = traceback.extract_tb(e.__traceback__)[-1]
        return f"{type(e).__name__}: {str(e).splitlines()[0][:110]}  ({os.path.basename(tb.filename)}:{tb.lineno})"


def jsbsim_check(name):
    """Does JSBSim 1.3.1 load the aircraft and fly 1 s from an air start without NaN? None if fine."""
    import math

    import tempfile

    import jsbsim
    cwd = os.getcwd()
    tmp = tempfile.mkdtemp(prefix="gpufdm_cov_")
    os.chdir(tmp)                               # some aircraft carry <output> directives that write CSV files
    try:
        jsbsim.FGJSBBase().debug_lvl = 0
        f = jsbsim.FGFDMExec(None)
        f.set_debug_level(0)
        if not f.load_model(name):
            return "load_model failed"
        f["ic/h-sl-ft"] = 5000.0
        f["ic/vc-kts"] = 150.0
        f.run_ic()
        for _ in range(60):
            f.run()
        if not math.isfinite(f["position/h-sl-ft"]):
            return "NaN"
        return None
    except Exception as e:                      # noqa: BLE001
        return f"{type(e).__name__}: {str(e).splitlines()[0][:100]}"
    finally:
        os.chdir(cwd)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("aircraft", nargs="*")
    ap.add_argument("--jsbsim", action="store_true")
    ap.add_argument("--no-build", action="store_true", help="static scan only")
    a = ap.parse_args()
    names = a.aircraft or list_aircraft()
    tally = collections.Counter()
    rows = []
    for n in names:
        try:
            m = scan(n)
        except Exception as e:                  # noqa: BLE001
            m = {"load": {f"{type(e).__name__}: {e}"}}
        for cat, items in m.items():
            for it in items:
                tally[f"{cat}:{it}"] += 1
        err = None if a.no_build else try_build(n)
        js = jsbsim_check(n) if a.jsbsim else None
        rows.append((n, m, err, js))
    clean = [n for n, m, err, _ in rows if not m]
    print(f"{len(names)} aircraft; nothing missing in the static scan: {len(clean)}")
    for n, m, err, js in rows:
        items = "; ".join(f"{c}: {', '.join(sorted(v))}" for c, v in sorted(m.items())) or "—"
        line = f"  {n:20s} {items}"
        if not a.no_build:
            line += f"\n  {'':20s} build: {'ok' if err is None else err}"
        if a.jsbsim:
            line += f"\n  {'':20s} JSBSim 1.3.1: {'ok' if js is None else js}"
        print(line)
    print("\nmissing, by number of aircraft:")
    for k, v in tally.most_common():
        print(f"  {v:3d}  {k}")


if __name__ == "__main__":
    main()
