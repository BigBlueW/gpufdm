"""The CPU JSBSim aircraft the golden set was recorded with: one F-16, the load and reset sequence written out.

Everything in gpufdm that needs "real JSBSim set up the same way" uses this (golden/record.py, golden/replay.py,
golden/replay_fdm.py's reference FDM, tests/test_ic.py), and the batched reset (gpufdm/ic.py, gpufdm/reset.py)
reproduces exactly this sequence:

    FGFDMExec(None), debug level 0, load_model("f16") (jsbsim's bundled model), set_dt(1/60)
    ic/lat-gc-deg, ic/long-gc-deg, ic/h-sl-ft, ic/vc-kts, ic/psi-true-deg, ic/theta-deg = 0, ic/phi-deg = 0
        (in this order: ic/vc-kts is converted with the IC altitude current at the time it is written)
    run_ic()                                   (RunIC: two dt = 0 passes)
    [gear/gear-cmd-norm, gear/gear-pos-norm, gear/unit[0..2]/pos-norm = 0]   (gear up: an air start)
    propulsion/starter_cmd = 1, [propulsion/refuel = 1], run()          (the starter frame)
    propulsion/active_engine = 1, propulsion/set-running = -1           (engine to steady state)
    fcs/{aileron,elevator,rudder,throttle}-cmd-norm = 0, 0, 0, 0.8

After reset the state is frame 0; each step writes the four commands (clamped to [-1, 1], throttle [0, 1]) and
calls run() once. A new FGFDMExec per reset: JSBSim's reset_to_initial_conditions keeps engine, filter and IC state.
"""
import os

import jsbsim

DT = 1.0 / 60.0
# the 20 per-aircraft values a controller sees (position, attitude, velocities, rates, load factor, α, β)
OWN_PROPS = [
    "position/lat-gc-deg", "position/long-gc-deg", "position/h-sl-ft",
    "attitude/phi-deg", "attitude/theta-deg", "attitude/psi-deg",
    "velocities/v-north-fps", "velocities/v-east-fps", "velocities/v-down-fps",
    "velocities/p-rad_sec", "velocities/q-rad_sec", "velocities/r-rad_sec",
    "velocities/vc-fps", "velocities/vt-fps", "accelerations/n-pilot-z-norm",
    "velocities/u-fps", "velocities/v-fps", "velocities/w-fps",
    "aero/alpha-deg", "aero/beta-deg",
]
# landing gear retracted, written right after run_ic() when gear_up (JSBSim loads the F-16 with the gear down)
GEAR_UP_PROPS = ["gear/gear-cmd-norm", "gear/gear-pos-norm",
                 "gear/unit[0]/pos-norm", "gear/unit[1]/pos-norm", "gear/unit[2]/pos-norm"]
CMD_PROPS = ["fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm", "fcs/throttle-cmd-norm"]
INIT_CMD = (0.0, 0.0, 0.0, 0.8)
ORIGIN = (23.060552, 121.948555)          # lat, lon (deg) of the single-aircraft golden runs


def new_fdm(dt=DT, aircraft="f16"):
    jsbsim.FGJSBBase().debug_lvl = 0
    f = jsbsim.FGFDMExec(None)
    f.set_debug_level(0)
    if os.environ.get("JSBSIM_AIRCRAFT_PATH"):   # another aircraft directory (gpufdm/model.py reads the same variable)
        f.set_aircraft_path(os.environ["JSBSIM_AIRCRAFT_PATH"])
    assert f.load_model(aircraft), f"JSBSim could not load {aircraft}"
    f.set_dt(dt)
    return f


def n_engines(f):
    """FGPropulsion engine count: one fcs/throttle-cmd-norm[i] per engine (FGFCS::AddThrottle)."""
    pm = f.get_property_manager()
    n = 0
    while pm.hasNode(f"fcs/throttle-cmd-norm[{n}]"):
        n += 1
    return n


def gear_up_props(f):
    """The F-16's GEAR_UP_PROPS, generalised: gear-cmd/pos-norm and every gear/unit[i]/pos-norm that exists."""
    pm = f.get_property_manager()
    out = [p for p in ("gear/gear-cmd-norm", "gear/gear-pos-norm") if pm.hasNode(p)]
    i = 0
    while pm.hasNode(f"gear/unit[{i}]/pos-norm"):
        out.append(f"gear/unit[{i}]/pos-norm")
        i += 1
    return out


def write_ic(f, lat_deg, lon_deg, alt_ft, psi_deg, vc_kts):
    """The seven IC writes, in order (altitude before calibrated airspeed)."""
    f["ic/lat-gc-deg"] = lat_deg
    f["ic/long-gc-deg"] = lon_deg
    f["ic/h-sl-ft"] = alt_ft
    f["ic/vc-kts"] = vc_kts
    f["ic/psi-true-deg"] = psi_deg
    f["ic/theta-deg"] = 0.0
    f["ic/phi-deg"] = 0.0


class Aircraft:
    def __init__(self, dt=DT, aircraft="f16"):
        self.dt = dt
        self.aircraft = aircraft
        self.fdm = None

    def reset(self, lat_deg, lon_deg, alt_ft, psi_deg, vc_kts, refuel=False, gear_up=False, overrides=None,
              starter_frame=True):
        """refuel: propulsion/refuel = 1 from the starter frame on (unlimited fuel); default off (fuel burns).
        gear_up: landing gear retracted right after run_ic(); default off (the gear stays down, as loaded).
        starter_frame=False: no starter command and no run() before set-running (the engines are still in tpTrim)."""
        self.fdm = f = new_fdm(self.dt, self.aircraft)
        self.n_eng = n_engines(f)
        pm = f.get_property_manager()
        for k, v in (overrides or {}).items():          # e.g. a tank's contents-lbs (tools/vs_jsbsim.py --set)
            f[k] = float(v)
        write_ic(f, lat_deg, lon_deg, alt_ft, psi_deg, vc_kts)
        f.run_ic()
        if gear_up:
            for p in (GEAR_UP_PROPS if self.aircraft == "f16" else gear_up_props(f)):
                f[p] = 0.0
        if starter_frame:
            if pm.hasNode("propulsion/starter_cmd"):          # tied only when there are turbine or piston engines
                f["propulsion/starter_cmd"] = 1
            if refuel:
                f["propulsion/refuel"] = 1
            f.run()
        elif refuel:
            f["propulsion/refuel"] = 1
        f["propulsion/active_engine"] = True
        f["propulsion/set-running"] = -1
        self.command(INIT_CMD, clamp=False)

    def command(self, cmd4, clamp=True):
        """aileron, elevator, rudder, throttle (normalised), clamped to [-1, 1] / [0, 1]; the throttle goes to
        every engine (fcs/throttle-cmd-norm[i])."""
        a, e, r, t = (float(x) for x in cmd4)
        if clamp:
            a, e, r, t = min(1.0, max(-1.0, a)), min(1.0, max(-1.0, e)), min(1.0, max(-1.0, r)), min(1.0, max(0.0, t))
        f = self.fdm
        f["fcs/aileron-cmd-norm"] = a
        f["fcs/elevator-cmd-norm"] = e
        f["fcs/rudder-cmd-norm"] = r
        if self.n_eng == 0:
            f["fcs/throttle-cmd-norm"] = t
        for i in range(self.n_eng):
            f[f"fcs/throttle-cmd-norm[{i}]"] = t

    def step(self):
        self.fdm.run()

    def raw(self):
        return [self.fdm[p] for p in OWN_PROPS]
