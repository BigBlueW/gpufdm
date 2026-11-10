"""Golden trajectories from real JSBSim 1.3.1 for validating the GPU port.

    OMP_NUM_THREADS=1 nice -n 10 python golden/record.py [--plugin <file.py>] \
        --out golden/data --workers 8 [--only open|closed|SCENARIO_PREFIX]

Aircraft setup: golden/driver.py (jsbsim's bundled f16, dt = 1/60, the IC writes, run_ic, engine start, refuel off
unless the scenario asks for it, initial commands (0, 0, 0, 0.8); commands clamped to their ranges).

Scenarios that need a pilot come from a plugin (--plugin, a Python file; the program that uses gpufdm provides it):
    flight_controller()   → ctl(thr, nz, p, raw) -> cmd4, a 60 Hz load-factor / roll-rate tracking controller
                            (the level / throttle-sweep / high-g / split-S / inverted / refuel scenarios)
    DUELS, duel(o0, o1, seed, Recorder, applied_cmd) -> (arrays, meta)   two-aircraft closed-loop runs
Without a plugin only the open-loop command schedules are recorded. The plugin's repository commit is stored as
driver_commit.

Frame convention (every run):
    frame 0      = state right after Aircraft.reset() (reset itself calls fdm.run() once)
    frame k ≥ 1  = state after the k-th step: cmd[k-1] was written to fcs/*-cmd-norm, then fdm.run()
    cmd[k]       = the (clamped) command applied going from frame k to k+1; cmd has T-1 rows for T frames.
A candidate FDM replays cmd open-loop from the frame-0 state and must reproduce the frames.
Closed-loop scenarios (flight-controller manoeuvres, rule-opponent duels) are recorded the same way: their commands
were computed from the golden state, but the stored sequence is replayed open-loop like any other.

Per run, one compressed npz with, for each aircraft `acN` (1 for single-aircraft runs, 2 for duels):
    acN_names   (C,)    property names (the whole JSBSim property catalog after reset, minus constant channels)
    acN_data    (T, C)  float64, every frame
    acN_const_names / acN_const_values   channels that never changed in this run (stored once)
    acN_cmd     (T-1, 4) aileron, elevator, rudder, throttle cmd-norm actually applied
    acN_Tl2b    (T, 3, 3) local-NED → body DCM (FGPropagate::GetTl2b); acN_Tec2b (T, 3, 3) ECEF → body
    acN_Faero   (T, 3)  FGAerodynamics::GetForces (body, lbs);  acN_Maero (T, 3) GetMoments_MRC (lbs·ft)
    acN_ic      (5,)    lat_deg, lon_deg, alt_ft, psi_deg, vc_kts passed to Aircraft.reset
plus `meta` (JSON string). manifest.json lists every run with its scenario, IC, frames and file.
"""
import argparse
import fnmatch
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import driver as D  # noqa: E402

DT = D.DT
PLUGIN = None            # path of the plugin file (set in each worker)
_plugin_mod = None


def load_plugin(path):
    """The plugin module (cached per process), or None."""
    global PLUGIN, _plugin_mod
    PLUGIN = path
    if path is None:
        return None
    if _plugin_mod is None or _plugin_mod.__file__ != os.path.abspath(path):
        import importlib.util
        spec = importlib.util.spec_from_file_location("golden_plugin", os.path.abspath(path))
        _plugin_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_plugin_mod)
    return _plugin_mod


# ---------------------------------------------------------------- recorder

# Properties JSBSim 1.3.1 never initializes while airborne (they hold leftover memory, e.g. 5e-310, that changes from
# process to process). Found by replay.py --verify-all: they were the only channels not reproduced bit for bit.
UNINITIALIZED = ["gear/unit*/side_friction_coeff"]


class Recorder:
    def __init__(self, fdm):
        self.f = fdm
        cat = fdm.query_property_catalog("")
        cat = cat if isinstance(cat, list) else cat.split("\n")
        self.names = [n for n in (c.split(" ")[0] for c in cat if c.strip())
                      if not any(fnmatch.fnmatch(n, p) for p in UNINITIALIZED)]
        self.rows, self.tl2b, self.tec2b, self.fa, self.ma = [], [], [], [], []

    def snap(self):
        f = self.f
        self.rows.append([f[n] for n in self.names])
        p = f.get_propagate()
        self.tl2b.append(np.array(p.get_Tl2b()).reshape(3, 3))
        self.tec2b.append(np.array(p.get_Tec2b()).reshape(3, 3))
        a = f.get_aerodynamics()
        self.fa.append(np.array(a.get_forces()).reshape(3))
        self.ma.append(np.array(a.get_moments_MRC()).reshape(3))

    def arrays(self, key, cmds, ic):
        d = np.array(self.rows, np.float64)
        var = ~np.all(d == d[:1], axis=0)
        names = np.array(self.names)
        return {f"{key}_names": names[var], f"{key}_data": d[:, var],
                f"{key}_const_names": names[~var], f"{key}_const_values": d[0, ~var],
                f"{key}_cmd": np.array(cmds, np.float64).reshape(-1, 4),
                f"{key}_Tl2b": np.array(self.tl2b), f"{key}_Tec2b": np.array(self.tec2b),
                f"{key}_Faero": np.array(self.fa), f"{key}_Maero": np.array(self.ma),
                f"{key}_ic": np.array(ic, np.float64)}


def applied_cmd(fdm):
    return [fdm[p] for p in ("fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm",
                             "fcs/rudder-cmd-norm", "fcs/throttle-cmd-norm")]


# ---------------------------------------------------------------- scenarios (single aircraft)
# A controller is ctl(k, fdm, raw) -> cmd4, called before step k (k = 0 .. T-2); raw = the 20 packet values.

def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def const(c):
    return lambda k, f, raw: c


def step_input(axis, amp, t0=1.0, dur=3.0, thr=0.8):
    def ctl(k, f, raw):
        c = [0.0, 0.0, 0.0, thr]
        if t0 <= k * DT < t0 + dur:
            c[axis] = amp
        return c
    return ctl


def doublet(axis, amp, t0=1.0, half=1.0, thr=0.8):
    def ctl(k, f, raw):
        c = [0.0, 0.0, 0.0, thr]
        t = k * DT
        if t0 <= t < t0 + half:
            c[axis] = amp
        elif t0 + half <= t < t0 + 2 * half:
            c[axis] = -amp
        return c
    return ctl


def throttle_sweep(levels=(0.0, 0.5, 1.0, 0.0), hold=15.0):
    """idle → mil → AB → idle (f16.xml doubles throttle-cmd-norm: 0.5 ≈ mil, 1.0 = full AB), wings level at 1 g
    via the flight controller so the run stays airborne and the engine spool-up/down is the dominant dynamics."""
    return PlanA(lambda t, raw: (levels[min(int(t // hold), len(levels) - 1)], 1.0, bank_hold(0.0, raw)))


class PlanA:
    """The plugin's 60 Hz flight controller (n_z, p tracking) driving a manoeuvre schedule."""
    needs_plugin = True

    def __init__(self, sched):
        pl = load_plugin(PLUGIN)
        assert pl is not None and hasattr(pl, "flight_controller"), "this scenario needs --plugin with flight_controller()"
        self.c, self.sched = pl.flight_controller(), sched

    def __call__(self, k, f, raw):
        thr, nz, p = self.sched(k * DT, raw)
        return list(self.c(thr, nz, p, raw))


def bank_hold(phi_target_deg, raw, k=2.0):
    return k * _wrap(math.radians(phi_target_deg) - math.radians(raw[3]))


def level(thr=0.8):
    return PlanA(lambda t, raw: (thr, 1.0, bank_hold(0.0, raw)))


def high_g_turn(g=7.0, bank=80.0):
    def s(t, raw):
        if t < 2.0:
            return 1.0, 1.0, bank_hold(bank, raw)
        return 1.0, g, bank_hold(bank, raw)
    return PlanA(s)


def split_s():
    st = {"phase": 0, "t": 0.0}

    def s(t, raw):
        phi = raw[3]
        if st["phase"] == 0:                       # roll inverted
            if abs(phi) > 170:
                st["phase"], st["t"] = 1, t
            return 0.6, 1.0, 2.5 * (1 if phi >= 0 else -1) if abs(phi) < 150 else bank_hold(180.0, raw)
        if st["phase"] == 1:                       # pull through (≈ 180° of pitch)
            if t - st["t"] > 1.0 and raw[4] > -10 and abs(phi) < 90:
                st["phase"] = 2
            return 0.6, 6.0, 0.0
        return 0.8, min(6.0, max(1.0, 1.0 - 0.15 * raw[4])), bank_hold(0.0, raw)   # wings level, pull out of the dive
    return PlanA(s)


def inverted(dur_roll=3.0):
    def s(t, raw):
        if t < dur_roll:
            return 0.9, 1.0, bank_hold(180.0, raw, k=3.0)
        return 0.9, -1.0, bank_hold(180.0, raw)
    return PlanA(s)


def high_aoa(elev=-1.0):
    """Throttle idle, full aft stick: slow down into the AoA limiter."""
    return lambda k, f, raw: [0.0, elev, 0.0, 0.0]


def random_pc(seed, hold=(0.5, 2.0), amp=(1.0, 0.6, 1.0)):
    rng = np.random.default_rng(seed)
    st = {"until": -1.0, "c": None}

    def ctl(k, f, raw):
        t = k * DT
        if t >= st["until"]:
            st["until"] = t + rng.uniform(*hold)
            st["c"] = [rng.uniform(-amp[0], amp[0]), rng.uniform(-amp[1], amp[1]),
                       rng.uniform(-amp[2], amp[2]), rng.uniform(0.0, 1.0)]
        return st["c"]
    return ctl


# (name, controller factory, seconds, list of (alt_ft, vc_kts))
IC_GRID = [(5000.0, 250.0), (15000.0, 340.0), (30000.0, 450.0)]
IC_MID = [(15000.0, 340.0)]
IC_HIGH = [(20000.0, 340.0), (30000.0, 300.0)]


def open_loop_scenarios():
    S = [("zero_cmd", lambda: const([0.0, 0.0, 0.0, 0.8]), 30.0, IC_GRID),
         ("level_fc", lambda: level(), 60.0, IC_GRID)]
    for axis, nm, amps in ((0, "aileron", (0.25, 1.0, -1.0)), (1, "elevator", (-0.3, 0.3, -1.0)),
                           (2, "rudder", (0.5, -1.0))):
        for a in amps:
            S.append((f"step_{nm}_{a:+.2f}", (lambda axis=axis, a=a: step_input(axis, a)), 12.0, IC_GRID))
            S.append((f"doublet_{nm}_{a:+.2f}", (lambda axis=axis, a=a: doublet(axis, a)), 12.0, IC_MID))
    S += [("throttle_idle_mil_ab_idle", lambda: throttle_sweep(), 60.0, IC_GRID),
          ("high_g_turn_7g", lambda: high_g_turn(), 30.0, IC_GRID),
          ("high_g_turn_9g", lambda: high_g_turn(g=9.0, bank=85.0), 20.0, IC_MID),
          ("split_s", lambda: split_s(), 30.0, IC_HIGH),
          ("low_speed_high_aoa", lambda: high_aoa(), 40.0, [(15000.0, 250.0), (25000.0, 250.0)]),
          ("inverted", lambda: inverted(), 25.0, IC_HIGH)]
    for s in range(8):
        S.append((f"random_pc_{s}", (lambda s=s: random_pc(1000 + s)), 60.0, [IC_GRID[s % 3]]))
    # propulsion/refuel (driver.Aircraft.reset(refuel=True), set before the starter frame; or switched on mid-run)
    S += [("refuel_ab", lambda: level(thr=1.0), 300.0, IC_MID),
          ("refuel_mil", lambda: level(thr=0.5), 120.0, IC_GRID),
          ("burn_then_refuel", lambda: level(thr=1.0), 300.0, IC_MID)]
    for s in range(6):     # milder, from altitude: stays airborne longer than the full-amplitude set above
        S.append((f"random_mild_{s}", (lambda s=s: random_pc(2000 + s, amp=(0.5, 0.25, 0.5))), 60.0,
                  [(25000.0, 340.0), (30000.0, 450.0)][s % 2:s % 2 + 1]))
    return S


# scenarios flown by PlanA (the plugin's flight controller)
NEEDS_PLUGIN = ("level_fc", "throttle_idle_mil_ab_idle", "high_g_turn_7g", "high_g_turn_9g", "split_s", "inverted",
                "refuel_ab", "refuel_mil", "burn_then_refuel")

REFUEL = {"refuel_ab": dict(refuel=True), "refuel_mil": dict(refuel=True),
          "burn_then_refuel": dict(refuel=False, refuel_on_s=60.0)}


def run_single(job):
    name, fac, seconds, alt, vc, out, plugin = job
    load_plugin(plugin)
    ac = D.Aircraft()
    ic = (D.ORIGIN[0], D.ORIGIN[1], alt, 0.0, vc)
    rf = REFUEL.get(name, {})
    ac.reset(*ic, refuel=bool(rf.get("refuel")))
    on_frame = int(round(rf["refuel_on_s"] / DT)) if "refuel_on_s" in rf else None
    ctl = dict((s[0], s[1]) for s in open_loop_scenarios())[name]()
    rec = Recorder(ac.fdm)
    rec.snap()
    cmds = []
    T = int(round(seconds / DT)) + 1
    stop = None
    for k in range(T - 1):
        raw = np.array(ac.raw())
        ac.command(ctl(k, ac.fdm, raw))
        cmds.append(applied_cmd(ac.fdm))
        if k == on_frame:
            ac.fdm["propulsion/refuel"] = 1                # before step k: frame k + 1 is the first refuelled
        ac.step()
        rec.snap()
        if ac.fdm["position/h-sl-ft"] < 300.0:             # hit the ground (no terrain logic in the golden)
            stop = "low_alt"
            break
    arr = rec.arrays("ac0", cmds, ic)
    tag = f"{name}__h{int(alt)}_v{int(vc)}"
    return _save(out, tag, arr, dict(kind="open", scenario=name, alt_ft=alt, vc_kts=vc, seconds=seconds,
                                     stopped=stop, n_aircraft=1, refuel=bool(rf.get("refuel")),
                                     refuel_on_frame=on_frame))


# ---------------------------------------------------------------- closed loop: two aircraft (the plugin's duels)

def run_duel(job):
    o0, o1, seed, out, plugin = job
    arr, meta = load_plugin(plugin).duel(o0, o1, seed, Recorder, applied_cmd)
    return _save(out, f"duel_{o0}_vs_{o1}__seed{seed}", arr, dict(meta, kind="closed", n_aircraft=2))


# ---------------------------------------------------------------- io

def _save(out, tag, arr, meta):
    import jsbsim
    meta = dict(meta, tag=tag, jsbsim=jsbsim.__version__, dt=DT, frames=int(arr["ac0_data"].shape[0]),
                refuel=meta.get("refuel", False), driver_commit=_git(os.path.dirname(os.path.abspath(PLUGIN or HERE))))
    path = os.path.join(out, tag + ".npz")
    np.savez_compressed(path, meta=json.dumps(meta), **arr)
    meta["file"] = os.path.basename(path)
    meta["sha256"] = hashlib.sha256(open(path, "rb").read()).hexdigest()
    return meta


def _git(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plugin", default=None, help="Python file with flight_controller() and DUELS / duel() "
                    "(see the docstring); without it only the open-loop schedules are recorded")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "data"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only", default="", help="'open', 'closed', or a scenario-name prefix")
    ap.add_argument("--duel-seeds", default="0,1")
    a = ap.parse_args()
    assert int(os.environ.get("OMP_NUM_THREADS", "0")) == 1, "set OMP_NUM_THREADS=1 (shared machine)"
    pl = load_plugin(a.plugin)
    os.makedirs(a.out, exist_ok=True)
    jobs_o = [(n, None, s, alt, vc, a.out, a.plugin) for n, _, s, ics in open_loop_scenarios() for alt, vc in ics
              if pl is not None or n not in NEEDS_PLUGIN]
    duels = getattr(pl, "DUELS", ()) if pl is not None else ()
    jobs_c = [(o0, o1, int(sd), a.out, a.plugin) for o0, o1 in duels for sd in a.duel_seeds.split(",")]
    if a.only == "open":
        jobs_c = []
    elif a.only == "closed":
        jobs_o = []
    elif a.only:
        jobs_o = [j for j in jobs_o if j[0].startswith(a.only)]
        jobs_c = [j for j in jobs_c if f"duel_{j[0]}_vs_{j[1]}".startswith(a.only)]
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=10) as p:
        metas = p.map(run_single, jobs_o, chunksize=1) + p.map(run_duel, jobs_c, chunksize=1)
    mpath = os.path.join(a.out, "manifest.json")
    old = json.load(open(mpath)) if os.path.exists(mpath) else {"runs": []}
    runs = {r["tag"]: r for r in old["runs"]}
    runs.update({m["tag"]: m for m in metas})
    import jsbsim
    root = jsbsim.get_default_root_dir()
    files = {rel: hashlib.sha256(open(os.path.join(root, rel), "rb").read()).hexdigest()
             for rel in ("aircraft/f16/f16.xml", "engine/F100-PW-229.xml", "engine/direct.xml")}
    json.dump({"format": "see golden/record.py docstring", "jsbsim": jsbsim.__version__,
               "model_files_sha256": files, "excluded_uninitialized": UNINITIALIZED,
               "runs": sorted(runs.values(), key=lambda r: r["tag"])},
              open(mpath, "w"), indent=1)
    print(f"{len(metas)} runs in {time.time() - t0:.0f} s → {a.out}")
    for m in metas:
        print(f"  {m['tag']:55s} {m['frames']:6d} frames  {m.get('stopped') or m.get('end') or ''}")


if __name__ == "__main__":
    main()
