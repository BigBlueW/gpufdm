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


def new_fdm(dt=DT):
    jsbsim.FGJSBBase().debug_lvl = 0
    f = jsbsim.FGFDMExec(None)
    f.set_debug_level(0)
    if os.environ.get("JSBSIM_AIRCRAFT_PATH"):   # another f16.xml (gpufdm/model.py reads the same variable)
        f.set_aircraft_path(os.environ["JSBSIM_AIRCRAFT_PATH"])
    f.load_model("f16")
    f.set_dt(dt)
    return f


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
    def __init__(self, dt=DT):
        self.dt = dt
        self.fdm = None

    def reset(self, lat_deg, lon_deg, alt_ft, psi_deg, vc_kts, refuel=False, gear_up=False):
        """refuel: propulsion/refuel = 1 from the starter frame on (unlimited fuel); default off (fuel burns).
        gear_up: landing gear retracted right after run_ic(); default off (the gear stays down, as loaded)."""
        self.fdm = f = new_fdm(self.dt)
        write_ic(f, lat_deg, lon_deg, alt_ft, psi_deg, vc_kts)
        f.run_ic()
        if gear_up:
            for p in GEAR_UP_PROPS:
                f[p] = 0.0
        f["propulsion/starter_cmd"] = 1
        if refuel:
            f["propulsion/refuel"] = 1
        f.run()
        f["propulsion/active_engine"] = True
        f["propulsion/set-running"] = -1
        for p, v in zip(CMD_PROPS, INIT_CMD):
            f[p] = v

    def command(self, cmd4):
        """aileron, elevator, rudder, throttle (normalised), clamped to [-1, 1] / [0, 1]."""
        a, e, r, t = cmd4
        f = self.fdm
        f["fcs/aileron-cmd-norm"] = min(1.0, max(-1.0, float(a)))
        f["fcs/elevator-cmd-norm"] = min(1.0, max(-1.0, float(e)))
        f["fcs/rudder-cmd-norm"] = min(1.0, max(-1.0, float(r)))
        f["fcs/throttle-cmd-norm"] = min(1.0, max(0.0, float(t)))

    def step(self):
        self.fdm.run()

    def raw(self):
        return [self.fdm[p] for p in OWN_PROPS]
