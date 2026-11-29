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
            if n not in seen and pm.hasNode(n):
                names.append(n)
                seen.add(n)
        _TEMPLATE[key] = {canon(n): f[n] for n in names
                          if not n.startswith(SKIP_PREFIX) and not n.endswith(SKIP_SUFFIX)}
    return _TEMPLATE[key]


class FDM(F.FDM):
    def __init__(self, device="cpu", n=None, aircraft="f16"):
        super().__init__(device, n, aircraft)

    # ------------------------------------------------------------------ engine phases before tpRun
    def _engine_outputs(self, P, thrust, n1, n2, ff_pps):
        """FGPropulsion::Run bookkeeping for one engine with the given thrust (direct thruster along body x)."""
        pr = self.prop
        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        dx = IN2FT * (cg[0] - pr.thr_loc[0])
        dy = IN2FT * (pr.thr_loc[1] - cg[1])
        dz = IN2FT * (cg[2] - pr.thr_loc[2])
        z = torch.zeros_like(thrust)
        Fb = [thrust, z, z]
        M = [dy * Fb[2] - dz * Fb[1], dz * Fb[0] - dx * Fb[2], dx * Fb[1] - dy * Fb[0]]
        for i, a in enumerate("xyz"):
            P[f"forces/fb{a}-prop-lbs"] = Fb[i]
        for i, a in enumerate("lmn"):
            P[f"moments/{a}-prop-lbsft"] = M[i]
        P["propulsion/engine/n1"] = n1
        P["propulsion/engine/n2"] = n2
        P["propulsion/engine/thrust-lbs"] = thrust
        P["propulsion/engine/fuel-flow-rate-pps"] = ff_pps
        total = torch.zeros_like(thrust)                            # tanks unchanged (no fuel flow yet)
        for i in range(len(pr.tanks)):
            total = total + P[tank_prop(i, "contents-lbs")]
        P["propulsion/total-fuel-lbs"] = total

    def _mil_thrust(self, P, thr):
        """FGTurbine::Trim() (the N2 it implies, no spool state), thr = throttle position (may exceed 1: afterburner)."""
        pr = self.prop
        get = lambda n: P[n]                                        # noqa: E731
        aug_cmd = torch.where(thr > 1.0, thr - 1.0, torch.zeros_like(thr))
        thr = torch.where(thr > 1.0, thr - aug_cmd, thr)
        idle = pr.mil * pr.idle_fn(get)
        mil = (pr.mil - idle) * pr.mil_fn(get)
        n2 = pr.idle_n2 + thr * pr.n2_f
        n2norm = (n2 - pr.idle_n2) / pr.n2_f
        thrust = (idle + (mil * n2norm * n2norm)) * (1.0 - pr.bleed)
        tdiff = (pr.max * pr.aug_fn(get)) - thrust
        return torch.where(aug_cmd > 0.0, thrust + (tdiff * torch.clamp(aug_cmd, max=1.0)), thrust)

    def _engine_trim(self, P, dt):
        """RunIC passes (TotalDeltaT = 0 → tpTrim). No fuel flow: tanks unchanged, fuel-flow property 0."""
        z = torch.zeros_like(P["fcs/throttle-pos-norm"])
        self._engine_outputs(P, self._mil_thrust(P, P["fcs/throttle-pos-norm"]), self._n1, self._n2, z)

    def _engine_spinup(self, P, dt):
        """The starter frame: tpTrim → tpOff (not running) → tpSpinUp. SpinUp(): N2 → 25.18 at 3 %/s, N1 → 5.21
        at 1 %/s (FGTurbine defaults; F100-PW-229 sets none of them), thrust 0, fuel flow 0."""
        self._n2 = torch.where(self._n2 < 25.18, torch.minimum(self._n2 + dt * 3.0, torch.full_like(self._n2, 25.18)),
                               self._n2)
        self._n1 = torch.where(self._n1 < 5.21, torch.minimum(self._n1 + dt * 1.0, torch.full_like(self._n1, 5.21)),
                               self._n1)
        z = torch.zeros_like(self._n1)
        self._engine_outputs(P, z, self._n1, self._n2, z)       # total-fuel-lbs: summed before DoRefuel
        if self._refuel is not None:                            # the driver sets propulsion/refuel before this run()
            pr = self.prop
            cap = torch.tensor([t["capacity"] for t in pr.tanks], dtype=torch.float64, device=z.device)
            contents = torch.stack([P[tank_prop(i, "contents-lbs")] for i in range(len(pr.tanks))], 1)
            pct = 100.0 * contents / cap                        # as Propulsion.step's DoRefuel
            notfull = pct < 99.99
            fill = (6000.0 / 60.0 * dt) / torch.clamp(notfull.sum(1), min=1).to(torch.float64)
            filled = torch.minimum(contents + fill[:, None], cap.expand_as(contents))
            contents = torch.where(self._refuel[:, None] & notfull, filled, contents)
            for i in range(len(pr.tanks)):
                P[tank_prop(i, "contents-lbs")] = contents[:, i]

    # ------------------------------------------------------------------ one FGFDMExec::Run with a given engine phase
    def _run(self, P, dt, engine, integrate):
        propagate.step(P, dt, integrate=integrate)
        inertial.step(P)
        atmosphere.step(P)
        self.fcs.step(P, dt)
        self.mb.step(P)
        auxiliary.step(P)
        engine(P, dt)
        self.aero.step(P)
        accelerations.aircraft_step(P)
        accelerations.step(P)

    def set_refuel(self, rows):
        """propulsion/refuel = 1 from now on for these rows (in place: a captured graph keeps seeing it)."""
        self.prop.refuel[rows] = True

    # ------------------------------------------------------------------ reset
    def reset(self, ic, mask=None, refuel=None, gear_up=False):
        """ic [n, 5]. mask [n] bool (optional, after a first full reset): only those rows are re-initialised.
        refuel [n] bool (optional): propulsion/refuel = 1 for those aircraft (golden/driver.py Aircraft.reset(refuel=True):
        set before the starter frame, so refuelling starts in it), kept in Propulsion.refuel afterwards.
        gear_up: landing gear retracted right after RunIC, for every reset row (golden/driver.py gear_up=True)."""
        if mask is not None:
            return self._reset_rows(ic, mask, refuel, gear_up)
        return self._reset_all(ic, refuel, gear_up)

    def _state_refs(self):
        """(object, attribute) of the per-aircraft state kept outside P (PID history, engine internals)."""
        return F.GraphedFDM._module_state(self)

    def _reset_rows(self, ic, mask, refuel=None, gear_up=False):
        mask = mask.to(self.device)
        idx = torch.nonzero(mask).flatten()                      # the one host sync of a masked reset
        if getattr(self, "_scratch", None) is None:
            self._scratch = FDM(self.device, aircraft=self.aircraft)
        sc = self._scratch
        sc._reset_all(ic.to(self.device).index_select(0, idx),
                      None if refuel is None else refuel.to(self.device).index_select(0, idx), gear_up)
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

    def _reset_all(self, ic, refuel=None, gear_up=False):
        ic = ic.to(device=self.device, dtype=torch.float64)
        like = ic[:, 0]
        self._refuel = None if refuel is None else refuel.to(self.device, torch.bool)
        P = _Tracked({n: torch.full_like(like, v) for n, v in loaded_template(self.aircraft).items()})
        for a in "xyz":
            P[f"_acc/body-accel-{a}"] = torch.zeros_like(like)      # FGAccelerations::InitModel
        IC.set_initial_state(IC.resolve(ic), P)
        self.fcs.reset(like)
        self._n1, self._n2 = torch.zeros_like(like), torch.zeros_like(like)

        # 2. RunIC: two passes at dt = 0, then InitializeDerivatives
        P["simulation/sim-time-sec"] = torch.zeros_like(like)
        self._run(P, 0.0, self._engine_trim, integrate=False)
        uvwidot_pass1 = [P[n].clone() for n in F.UVWIDOT]
        self._run(P, 0.0, self._engine_trim, integrate=False)
        for i in range(3):
            P[f"_prop/vel_h1[{i}]"] = P[F.VI[i]].clone()
            P[f"_prop/vel_h2[{i}]"] = P[F.VI[i]].clone()
            P[f"_prop/acc_h1[{i}]"] = uvwidot_pass1[i]
        if gear_up:                                             # 2b. landing gear retracted
            for k in GEAR_UP:
                P[k] = torch.zeros_like(like)

        # 3. starter + run()
        P["simulation/sim-time-sec"] = P["simulation/sim-time-sec"] + F.DT
        self._run(P, F.DT, self._engine_spinup, integrate=True)

        # 4. set-running: FGPropulsion::SetEngineRunning also sets the FCS mixture command and position to 1
        for i in range(len(self.ac.engines)):
            P[indexed("fcs/mixture-cmd-norm", i)] = torch.ones_like(like)
            P[indexed("fcs/mixture-pos-norm", i)] = torch.ones_like(like)
        # GetSteadyState converges to N1 = N2 = 100 (throttle 1), military thrust
        full = torch.full_like(like, 100.0)
        thrust = self._mil_thrust(P, torch.ones_like(like))
        total = P["propulsion/total-fuel-lbs"]                  # GetSteadyState does not re-sum the tanks: the
        self._engine_outputs(P, thrust, full, full.clone(), P["propulsion/engine/fuel-flow-rate-pps"])
        P["propulsion/total-fuel-lbs"] = total                  # starter frame's (pre-refuel) total stays
        self.prop.reset_from(P)
        self.prop.refuel = (torch.zeros_like(like, dtype=torch.bool) if self._refuel is None
                            else self._refuel.clone())

        # 5. commands
        for n, v in zip(F.CMD, RESET_CMD):
            P[n] = torch.full_like(like, v)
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
