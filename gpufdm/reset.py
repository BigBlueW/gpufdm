"""FDM.reset(ic): the reset sequence in golden/driver.py, batched — FGFDMExec::RunIC and the engine start, from nothing but the IC.

    sim = FDM(device)                 # or GraphedFDM(device) (CUDA graph; captured on the first step)
    sim.reset(ic)                     # ic [n, 5]: lat_gc_deg, lon_deg, alt_ft, psi_deg, vc_kts
    sim.step(cmd)                     # as gpufdm.fdm.FDM
    sim.reset(ic, mask)               # later: re-initialise only the rows where mask [n] (bool) is set; the rest
                                      # continue untouched. Result identical to a fresh reset of those aircraft.

What that reset does, and what each step leaves behind (JSBSim 1.3.1):
  0. load_model + set_dt: every property at its post-load value — identical for every aircraft, so they are read
     once from a freshly loaded JSBSim (loaded_template()). Accelerations, aerodynamic forces, auxiliary values,
     FCS outputs, PID state start at zero (InitModel).
  1. ic/* writes: ic.resolve() (FGInitialCondition, incl. the ~1e-13 fps wind residue).
  2. run_ic() = RunIC: SuspendIntegration (dt = 0); Initialize = SetInitialState + SetWindNED(IC wind) + Run();
     Run() again; Propagate::InitializeDerivatives; ResumeIntegration. The two dt = 0 passes run every model:
     propagate rebuilds the frames without integrating, the FCS steps with its own load-time dt (1/120 s — so
     kinematics and PIDs do move, e.g. the g-load PID integrator lands on 6.25e-6), the engine is in tpTrim
     (thrust = Trim(): N2 from the throttle position, no spool state, no fuel flow). InitializeDerivatives fills
     every history with the current value — except that Propagate's derivative inputs were loaded at the start of
     pass 2, so the AB2 history of uvw_i-dot is pass 1's output.
  2b. gear_up (optional): gear/gear-cmd-norm, gear/gear-pos-norm and the three gear/unit[i]/pos-norm := 0. JSBSim
     loads the F-16 with the gear down (CDgear: about as much drag as the rest of the airframe at cruise); the
     gear kinematic then holds 0 (command 0, position 0) and the gear-dependent switches (leading-edge flap,
     speedbrake limit) read it from P like any other property.
  3. starter_cmd = 1; run(): one full frame. Engine: tpTrim with dt > 0 and not Running → tpOff, Cutoff; Starter
     → tpSpinUp: thrust 0, N1/N2 creep toward ignition speed.
  4. set-running = -1: FGPropulsion::InitRunning → SetEngineRunning (throttle 1) → FGTurbine::InitRunning →
     GetSteadyState (0.5 s steps until thrust is steady): N1 = N2 = 100 exactly (Seek clamps on its target),
     thrust = military thrust at the current flight condition, the internal fuel flow at its target. This writes
     only engine properties and the propulsion force/moment sums (forces/f?-prop-lbs, moments/?-prop-lbsft); the
     aircraft totals and accelerations keep step 3's values. The engine state then goes to Propulsion.reset_from.
  5. commands (0, 0, 0, 0.8) are written; nothing runs. This P is golden frame 0.
"""
import torch

from gpufdm import accelerations, atmosphere, auxiliary, inertial, massbalance, propagate
from gpufdm import fdm as F
from gpufdm import ic as IC
from gpufdm.props import indexed
from gpufdm.propulsion import tank_prop

SKIP_PREFIX = ("contact/", "orbital/")      # uninitialised memory in JSBSim after load (as are the two below); never read
SKIP_SUFFIX = ("/side_friction_coeff", "/AGL-ft")
RESET_CMD = (0.0, 0.0, 0.0, 0.8)
# golden/driver.py GEAR_UP_PROPS as P keys (unit[0] is registered without the index)
GEAR_UP = ("gear/gear-cmd-norm", "gear/gear-pos-norm",
           "gear/unit/pos-norm", "gear/unit[1]/pos-norm", "gear/unit[2]/pos-norm")
IN2FT = 1.0 / 12.0


def gear_up_keys(P):
    """golden/driver.py gear_up_props as P keys: gear-cmd/pos-norm and every gear/unit[i]/pos-norm."""
    out = [k for k in ("gear/gear-cmd-norm", "gear/gear-pos-norm") if k in P]
    i = 0
    while indexed("gear/unit", i) + "/pos-norm" in P:
        out.append(indexed("gear/unit", i) + "/pos-norm")
        i += 1
    return out

_TEMPLATE = {}


class _Tracked(dict):
    """P during reset: remembers every key a model writes."""

    def __init__(self, *a):
        super().__init__(*a)
        self.written = set()

    def __setitem__(self, k, v):
        self.written.add(k)
        super().__setitem__(k, v)

    def update(self, *a, **kw):
        d = dict(*a, **kw)
        self.written.update(d)
        super().update(d)


def referenced_properties(ac):
    """Every token that looks like a property path in the aircraft's resolved XML (text and attribute values)."""
    import re
    from gpufdm.props import canon
    pat = re.compile(r"^-?/?[A-Za-z_][\w\-\.\[\]/]*/[\w\-\.\[\]]+$")
    docs = [ac.root] + [e["doc"] for e in ac.engines if e["doc"] is not None] + \
        [e["thruster_doc"] for e in ac.engines if e["thruster_doc"] is not None]
    out = set()
    for d in docs:
        for el in d.iter():
            for t in [el.text or ""] + list(el.attrib.values()):
                for tok in t.split():
                    if pat.match(tok) and "#" not in tok:
                        out.add(canon(tok.lstrip("-")))
    return out


def loaded_template(aircraft="f16"):
    """{property: value} of a JSBSim aircraft right after load_model + set_dt(1/60), as golden/driver.py creates it
    (from JSBSIM_AIRCRAFT_PATH when that is set, like gpufdm.model and the driver)."""
    import os
    key = (os.environ.get("JSBSIM_AIRCRAFT_PATH"), aircraft)
    if key not in _TEMPLATE:
        import jsbsim
        jsbsim.FGJSBBase().debug_lvl = 0
        f = jsbsim.FGFDMExec(None)
        f.set_debug_level(0)
        if key[0]:
            f.set_aircraft_path(key[0])
        f.load_model(aircraft)
        f.set_dt(F.DT)
        names = [ln.split(" (")[0].strip() for ln in f.query_property_catalog("").splitlines() if ln.strip()]
        # the catalog lists only leaves registered through FGPropertyManager: a component output that also has
        # children (a PID's .../initial-integrator-value) and plain tree nodes (/sim/...) are missing. Add every
        # property path the aircraft's XML mentions that exists in the loaded tree.
        pm = f.get_property_manager()
        from gpufdm.model import load_aircraft
        from gpufdm.props import canon
        seen = set(names)
        for n in sorted(referenced_properties(load_aircraft(aircraft))):
            try:
                ok = n not in seen and pm.hasNode(n)
            except RuntimeError:                        # a token that is not a legal property name
                ok = False
            if ok:
                names.append(n)
                seen.add(n)
        _TEMPLATE[key] = {canon(n): f[n] for n in names
                          if not n.startswith(SKIP_PREFIX) and not n.endswith(SKIP_SUFFIX)}
    return _TEMPLATE[key]


class FDM(F.FDM):
    def __init__(self, device="cpu", n=None, aircraft="f16", diagnostics=None):
        super().__init__(device, n, aircraft, diagnostics)

    # ------------------------------------------------------------------ one FGFDMExec::Run
    def _run(self, P, dt, integrate):
        propagate.step(P, dt, integrate=integrate, want=self.want)
        inertial.step(P)
        atmosphere.step(P)
        self.fcs.step(P, dt)
        self.mb.step(P)
        auxiliary.step(P, want=self.want)
        self.prop.step(P, dt)
        self.aero.step(P)
        if self.want(self.ground.names):
            self.ground.step(P)
        self.ext.step(P)
        accelerations.aircraft_step(P)
        accelerations.step(P)

    def set_refuel(self, rows):
        """propulsion/refuel = 1 from now on for these rows (in place: a captured graph keeps seeing it)."""
        self.prop.refuel[rows] = True

    # ------------------------------------------------------------------ reset
    def reset(self, ic, mask=None, refuel=None, gear_up=False, overrides=None, starter_frame=True):
        """ic [n, 5]. overrides: {property: value} written right after load (golden/driver.py Aircraft.reset). mask [n] bool (optional, after a first full reset): only those rows are re-initialised.
        refuel [n] bool (optional): propulsion/refuel = 1 for those aircraft (golden/driver.py Aircraft.reset(refuel=True):
        set before the starter frame, so refuelling starts in it), kept in Propulsion.refuel afterwards.
        gear_up: landing gear retracted right after RunIC, for every reset row (golden/driver.py gear_up=True).
        starter_frame=False: no starter command and no frame before set-running (golden/driver.py starter_frame=False)."""
        self._overrides = dict(overrides or {})
        if mask is not None:
            return self._reset_rows(ic, mask, refuel, gear_up, starter_frame)
        return self._reset_all(ic, refuel, gear_up, starter_frame)

    def _state_refs(self):
        """(object, attribute) of the per-aircraft state kept outside P (PID history, engine internals)."""
        return F.GraphedFDM._module_state(self)

    def _reset_rows(self, ic, mask, refuel=None, gear_up=False, starter_frame=True):
        mask = mask.to(self.device)
        idx = torch.nonzero(mask).flatten()                      # the one host sync of a masked reset
        if getattr(self, "_scratch", None) is None:
            self._scratch = FDM(self.device, aircraft=self.aircraft, diagnostics=self.diagnostics)
        sc = self._scratch
        sc._reset_all(ic.to(self.device).index_select(0, idx),
                      None if refuel is None else refuel.to(self.device).index_select(0, idx), gear_up, starter_frame)
        return self.copy_rows(idx, sc)

    def copy_rows(self, idx, src, src_idx=None):
        """Rows idx of this simulator := rows src_idx (default: all, in order) of another reset FDM — P and the
        per-aircraft module state (PID history, engine internals, refuel). index_copy: no host synchronisation."""
        assert set(src.P) <= set(self.P), sorted(set(src.P) - set(self.P))[:5]
        # keys only in self.P are outputs a step creates (nothing reads them before the next step rewrites them,
        # or a fresh simulator could not run): left as they are
        inplace = getattr(self, "graph", None) is not None      # CUDA graph: static buffers, written in place
        pick = (lambda t: t) if src_idx is None else (lambda t: t.index_select(0, src_idx))
        for k in src.P:                                          # (each buffer its own tensor, see capture);
            v, x = self.P[k], pick(src.P[k]).to(self.P[k].dtype)  # eager: P values may alias → out of place
            if inplace:
                v.index_copy_(0, idx, x)
            else:
                self.P[k] = v.index_copy(0, idx, x)
        for (o, a), (o2, a2) in zip(self._state_refs(), src._state_refs()):
            v, x = getattr(o, a), pick(getattr(o2, a2)).to(getattr(o, a).dtype)
            if inplace:
                v.index_copy_(0, idx, x)
            else:
                setattr(o, a, v.index_copy(0, idx, x))
        return self.P

    def _reset_all(self, ic, refuel=None, gear_up=False, starter_frame=True):
        ic = ic.to(device=self.device, dtype=torch.float64)
        like = ic[:, 0]
        self._refuel = None if refuel is None else refuel.to(self.device, torch.bool)
        P = _Tracked({n: torch.full_like(like, v) for n, v in loaded_template(self.aircraft).items()})
        for a in "xyz":
            P[f"_acc/body-accel-{a}"] = torch.zeros_like(like)      # FGAccelerations::InitModel
        from gpufdm.props import canon
        for k, v in getattr(self, "_overrides", {}).items():       # property writes right after load
            k = canon(k)
            if k.startswith("propulsion/tank") and k.endswith("/contents-lbs"):
                t = next(t for t in self.prop.tanks if tank_prop(t.i, "contents-lbs") == k)
                v = min(float(v), t.capacity)                       # FGTank::SetContents
            P[k] = torch.full_like(like, float(v))
        IC.set_initial_state(IC.resolve(ic), P)
        self.fcs.reset(like)
        self.prop.refuel = None
        self.prop.dump = None
        self.prop.active = -1                                     # active_engine is -1 until the driver sets it
        self.prop.reset_to_ic(P)

        # 2. RunIC: two passes at dt = 0, then InitializeDerivatives
        P["simulation/sim-time-sec"] = torch.zeros_like(like)
        self._run(P, 0.0, integrate=False)
        uvwidot_pass1 = [P[n].clone() for n in F.UVWIDOT]
        self._run(P, 0.0, integrate=False)
        for i in range(3):
            P[f"_prop/vel_h1[{i}]"] = P[F.VI[i]].clone()
            P[f"_prop/vel_h2[{i}]"] = P[F.VI[i]].clone()
            P[f"_prop/acc_h1[{i}]"] = uvwidot_pass1[i]
        if gear_up:                                             # 2b. landing gear retracted
            for k in (GEAR_UP if self.aircraft == "f16" else gear_up_keys(P)):
                P[k] = torch.zeros_like(like)

        # 3. starter + run(): propulsion/starter_cmd = 1 reaches every engine (active_engine is still -1)
        if starter_frame:
            self.prop.set_starter(True)
        if self._refuel is not None:                            # the driver sets propulsion/refuel before this run()
            self.prop.refuel = self._refuel.clone()
        if starter_frame:
            P["simulation/sim-time-sec"] = P["simulation/sim-time-sec"] + F.DT
            if "simulation/frame" in P:                                 # IncrTime: Frame++ (not while suspended)
                P["simulation/frame"] = P["simulation/frame"] + 1.0
            self._run(P, F.DT, integrate=True)
        elif "simulation/frame" in P:                               # (still written by every step)
            P["simulation/frame"] = P["simulation/frame"] + 0.0

        # 4. propulsion/active_engine = 1 (later starter/cutoff writes reach only engine 1 of a multi-engine
        #    aircraft), propulsion/set-running = -1
        self.prop.active = 1 if len(self.prop.engines) > 1 else -1
        self.prop.init_running(P, F.DT)
        self.prop._write_flags(P)

        # 5. commands
        F.write_cmd(P, torch.tensor([RESET_CMD], dtype=torch.float64, device=like.device).repeat(like.shape[0], 1),
                    self.n_engines)
        # properties no model here ever writes keep their post-load value (ic/*, the stability/wind-axis aero
        # extras, distances from start, hook, ...): still in P for anything that reads them, listed as unmodeled
        self.unmodeled = set(P) - P.written
        self.P = dict(P)
        return self.P


class GraphedFDM(FDM, F.GraphedFDM):
    """reset() as FDM; the frame is captured as a CUDA graph on the first step() after the first full reset, and
    later resets (full or masked) write into the graph's static buffers, so the graph stays valid."""

    def reset(self, ic, mask=None, refuel=None, gear_up=False):
        if getattr(self, "graph", None) is None:
            return FDM.reset(self, ic, mask, refuel, gear_up)
        if mask is None:
            mask = torch.ones(ic.shape[0], dtype=torch.bool, device=self.device)
        return self._reset_rows(ic, mask, refuel, gear_up)

    def step(self, cmd):
        if getattr(self, "graph", None) is None:
            self.capture(cmd)
        return F.GraphedFDM.step(self, cmd)
