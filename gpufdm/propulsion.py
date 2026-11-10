"""FGPropulsion + FGTurbine (augmethod 2, F100-PW-229) + FGTank, batched, for a running engine that can starve.

Covers the phases the duel can reach: tpRun (engine running) and tpOff after fuel starvation (windmilling,
no thrust). Start / spin-up / stall / seize / trim are not modelled; reset puts the engine straight into the
running state, the way golden/driver.py's reset does (propulsion/set-running = -1).

Order inside one frame (FGPropulsion::Run): engine Calculate (uses the Starved flag set in the previous frame),
then ConsumeFuel (drains the tanks with fuel equally, then sets Starved for the next frame), then forces.

Inputs from P: fcs/throttle-pos-norm, velocities/mach, atmosphere/density-altitude, aero/qbar-psf,
atmosphere/T-R, atmosphere/rho-slugs_ft3 and rho-sl-slugs_ft3 (density ratio), inertia/cg-{x,y,z}-in.
Outputs to P: propulsion/engine/{n1,n2,thrust-lbs,fuel-flow-rate-pps}, propulsion/tank[i]/contents-lbs (tank 0 has no [0]),
propulsion/total-fuel-lbs, forces/fb{x,y,z}-prop-lbs and moments/{l,m,n}-prop-lbsft (body, about the CG).
"""
import math

import torch

from gpufdm import jsbmath as JM
from gpufdm.xmlfn import Function

IN2FT = 1.0 / 12.0


def tank_prop(i, leaf):
    """JSBSim names the first of an indexed property without [0]: propulsion/tank/..., propulsion/tank[1]/..."""
    return f"propulsion/tank/{leaf}" if i == 0 else f"propulsion/tank[{i}]/{leaf}"


def _seek(v, target, accel, decel, dt):
    """FGTurbine::Seek: move toward target at accel (up) / decel (down) per second, no overshoot."""
    down = torch.maximum(v - dt * decel, target)
    up = torch.minimum(v + dt * accel, target)
    return torch.where(v > target, down, torch.where(v < target, up, v))


class Propulsion:
    def __init__(self, aircraft_root, engine_root, device=None):
        e = engine_root

        def num(tag, default):
            el = e.find(tag)
            return float(el.text) if el is not None else default
        self.mil = num("milthrust", 10000.0)
        self.max = num("maxthrust", 10000.0)
        self.bpr = num("bypassratio", 0.0)
        self.tsfc = num("tsfc", 0.8)
        self.atsfc = num("atsfc", 1.7)
        self.idle_n1, self.idle_n2 = num("idlen1", 30.0), num("idlen2", 60.0)
        self.max_n1, self.max_n2 = num("maxn1", 100.0), num("maxn2", 100.0)
        self.n1_spindown, self.n2_spindown = num("n1spindown", 2.0), num("n2spindown", 2.0)
        self.bleed = num("bleed", 0.0)
        assert int(num("augmented", 0)) == 1 and int(num("augmethod", 0)) == 2, "only augmethod 2 is ported"
        assert int(num("injected", 0)) == 0
        fns = {f.get("name"): Function(f, device) for f in e.findall("function")}
        self.idle_fn, self.mil_fn, self.aug_fn = fns["IdleThrust"], fns["MilThrust"], fns["AugThrust"]
        assert not any(n in fns for n in ("N1SpoolUp", "N1SpoolDown", "N2SpoolUp", "N2SpoolDown"))
        self.idle_ff = math.pow(self.mil, 0.2) * 107.0
        self.n1_f, self.n2_f = self.max_n1 - self.idle_n1, self.max_n2 - self.idle_n2
        # FGSpoolUp defaults: delay = factor * 90 / (BPR + 3)
        self.d_up1, self.d_dn1 = 1.0 * 90.0 / (self.bpr + 3.0), 2.4 * 90.0 / (self.bpr + 3.0)
        self.d_up2, self.d_dn2 = 1.0 * 90.0 / (self.bpr + 3.0), 3.0 * 90.0 / (self.bpr + 3.0)

        prop = aircraft_root.find("propulsion")
        eng = prop.find("engine")
        self.feed = [int(f.text) for f in eng.findall("feed")]
        th = eng.find("thruster")
        loc = th.find("location")
        assert loc.get("unit", "IN") == "IN"
        self.thr_loc = [float(loc.find(k).text) for k in ("x", "y", "z")]
        ori = th.find("orient")
        assert all(abs(float(ori.find(k).text)) == 0.0 for k in ("roll", "pitch", "yaw")), "thruster orientation ported only for 0"
        self.tanks = []
        for t in prop.findall("tank"):
            assert t.get("type") == "FUEL"
            pri = t.find("priority")
            un = t.find("unusable")
            self.tanks.append(dict(priority=int(pri.text) if pri is not None else 1,
                                   unusable=float(un.text) if un is not None else 0.0,
                                   capacity=float(t.find("capacity").text)))
        assert all(t["priority"] == 1 for t in self.tanks), "tank priorities other than 1 not ported"
        self._const_cache = {}

    def reset_from(self, P):
        """Take the engine state from properties (golden frame, or a reset done elsewhere)."""
        # propulsion/set-running = -1 → FGPropulsion::InitRunning → GetSteadyState(): the engine is time-marched
        # (dt = 0.5 s, up to 6000 steps) until thrust is steady, so every seek has converged to its target:
        # N1/N2 sit at their targets (recorded), and the internal fuel flow sits at max(dry thrust · TSFC, IdleFF)
        # for that N2. (Golden: N2 = 100, i.e. military power, dry.) The fuel-flow PROPERTY is not updated by that
        # trim loop (CalcFuelNeed is not called), so it cannot be used to initialise the internal flow.
        get = lambda n: P[n]                                        # noqa: E731
        self.n1 = P["propulsion/engine/n1"].clone()
        self.n2 = P["propulsion/engine/n2"].clone()
        self.n2norm = JM.div(self.n2 - self.idle_n2, self.n2_f)
        idlethrust = self.mil * self.idle_fn(get)
        thrust = idlethrust + (self.mil - idlethrust) * self.mil_fn(get) * self.n2norm * self.n2norm
        tsfc = self.tsfc * torch.sqrt(JM.div(P["atmosphere/T-R"], 389.7)) * (0.84 + (1.0 - self.n2norm) * (1.0 - self.n2norm))
        self.ff = torch.clamp(thrust * tsfc, min=self.idle_ff)
        # Augmentation is not a property; right after reset the engine has not run a tpRun frame yet → false
        self.aug = torch.zeros_like(self.n2, dtype=torch.bool)
        self.contents = torch.stack([P[tank_prop(i, "contents-lbs")] for i in range(len(self.tanks))], 1).clone()
        self.starved = ~self._has_fuel().any(1)
        if getattr(self, "refuel", None) is None or self.refuel.shape != self.starved.shape:
            self.refuel = torch.zeros_like(self.starved)   # per-row propulsion/refuel (FGPropulsion::refuel)
        # propulsion/engine/fuel-flow-rate-pps is FGEngine::FuelFlowRate, written only by CalcFuelNeed
        self.ff_prop = P["propulsion/engine/fuel-flow-rate-pps"].clone()
        self.off = self.starved.clone()          # tpOff latches once starved (no restart in the air here)

    def _consts(self, dev):
        c = self._const_cache.get(dev)
        if c is None:
            un = torch.tensor([t["unusable"] for t in self.tanks], dtype=torch.float64, device=dev)
            fed = torch.zeros(len(self.tanks), dtype=torch.bool, device=dev)
            fed[self.feed] = True
            cap = torch.tensor([t["capacity"] for t in self.tanks], dtype=torch.float64, device=dev)
            c = self._const_cache[dev] = (un, fed, cap)
        return c

    def _has_fuel(self):
        un, fed, _ = self._consts(self.contents.device)
        return (self.contents > un) & fed

    def step(self, P, dt):
        get = lambda n: P[n]                                        # noqa: E731
        thr = P["fcs/throttle-pos-norm"]
        aug_cmd = torch.where(thr > 1.0, thr - 1.0, torch.zeros_like(thr))
        thr = thr - aug_cmd
        qbar = P["aero/qbar-psf"]
        T = P["atmosphere/T-R"]
        dens_ratio = P["atmosphere/rho-slugs_ft3"] / P["atmosphere/rho-sl-slugs_ft3"]   # FGAtmosphere::GetDensityRatio
        self.off = self.off | self.starved

        # --- tpRun ---
        idlethrust = self.mil * self.idle_fn(get)
        milthrust = (self.mil - idlethrust) * self.mil_fn(get)
        n = torch.clamp(self.n2norm + 0.1, max=1.0)
        spool = 1.0 + 3.0 * (1.0 - n) * (1.0 - n) * (1.0 - n) + (1.0 - dens_ratio)     # FGSpoolUp, left to right
        n2_run = _seek(self.n2, self.idle_n2 + thr * self.n2_f, JM.rdiv(self.d_up2, spool), JM.rdiv(self.d_dn2, spool), dt)
        n1_run = _seek(self.n1, self.idle_n1 + thr * self.n1_f, JM.rdiv(self.d_up1, spool), JM.rdiv(self.d_dn1, spool), dt)
        n2norm_run = JM.div(n2_run - self.idle_n2, self.n2_f)
        thrust = idlethrust + milthrust * n2norm_run * n2norm_run
        # dry branch (runs when not already augmenting, using the Augmentation flag from the previous frame)
        tsfc = self.tsfc * torch.sqrt(JM.div(T, 389.7)) * (0.84 + (1.0 - n2norm_run) * (1.0 - n2norm_run))
        ff_dry = torch.clamp(_seek(self.ff, thrust * tsfc, 1000.0, 10000.0, dt), min=self.idle_ff)
        thrust_dry = thrust * (1.0 - self.bleed)
        ff_run = torch.where(self.aug, self.ff, ff_dry)
        thrust = torch.where(self.aug, thrust, thrust_dry)
        # augmethod 2
        aug_on = aug_cmd > 0.0
        tdiff = self.max * self.aug_fn(get) - thrust
        thrust_ab = thrust + tdiff * torch.clamp(aug_cmd, max=1.0)
        ff_ab = _seek(ff_run, thrust_ab * self.atsfc, 5000.0, 10000.0, dt)
        thrust_run = torch.where(aug_on, thrust_ab, thrust)
        ff_run = torch.where(aug_on, ff_ab, ff_run)
        aug_run = aug_on

        # --- tpOff (starved): windmill, no thrust ---
        ff_off = _seek(self.ff, torch.zeros_like(self.ff), 1000.0, 10000.0, dt)
        n1_off = _seek(self.n1, JM.div(qbar, 10.0), self.n1 / 2.0 + 0.1, JM.div(self.n1, self.n1_spindown), dt)
        n2_off = _seek(self.n2, JM.div(qbar, 15.0), self.n2 / 2.0 + 0.1, JM.div(self.n2, self.n2_spindown), dt)

        off = self.off
        self.n1 = torch.where(off, n1_off, n1_run)
        self.n2 = torch.where(off, n2_off, n2_run)
        self.ff = torch.where(off, ff_off, ff_run)
        thrust = torch.where(off, torch.zeros_like(thrust_run), thrust_run)
        self.aug = torch.where(off, torch.zeros_like(aug_run), aug_run)
        # N2norm is only updated in tpRun
        self.n2norm = torch.where(off, self.n2norm, n2norm_run)

        # --- ConsumeFuel: equal split over the fed tanks that still have fuel, then the Starved flag ---
        has = self._has_fuel()
        n_with = has.sum(1)
        starved = n_with == 0
        need = JM.div(self.ff, 3600.0) * dt
        per = need / torch.clamp(n_with, min=1).to(torch.float64)
        un, _, cap = self._consts(self.contents.device)
        drained = torch.where(self.contents - per[:, None] >= un, self.contents - per[:, None],
                              torch.where(self.contents > un, un.expand_as(self.contents), self.contents))
        self.contents = torch.where(has & ~starved[:, None], drained, self.contents)
        self.starved = starved
        # CalcFuelNeed (the only writer of the fuel-flow property) is skipped when starved → the property freezes
        self.ff_prop = torch.where(starved, self.ff_prop, JM.div(self.ff, 3600.0))

        # --- forces / moments (direct thruster along body x at the thruster location) ---
        cg = [P["inertia/cg-x-in"], P["inertia/cg-y-in"], P["inertia/cg-z-in"]]
        dx = IN2FT * (cg[0] - self.thr_loc[0])                      # FGMassBalance::StructuralToBody
        dy = IN2FT * (self.thr_loc[1] - cg[1])
        dz = IN2FT * (cg[2] - self.thr_loc[2])
        z = torch.zeros_like(thrust)
        # FGForce::GetBodyForces: vM = vMn + vDXYZ × vFb with vFb = (T, 0, 0) (jsbmath.cross order)
        F = [thrust, z, z]
        M = [dy * F[2] - dz * F[1], dz * F[0] - dx * F[2], dx * F[1] - dy * F[0]]
        for i, a in enumerate("xyz"):
            P[f"forces/fb{a}-prop-lbs"] = F[i]
        for i, a in enumerate("lmn"):
            P[f"moments/{a}-prop-lbsft"] = M[i]

        P["propulsion/engine/n1"] = self.n1
        P["propulsion/engine/n2"] = self.n2
        P["propulsion/engine/thrust-lbs"] = thrust
        P["propulsion/engine/fuel-flow-rate-pps"] = self.ff_prop
        P["_prop/augmentation"] = self.aug.to(torch.float64)
        # FGPropulsion::Run sums TotalFuelQuantity over the tanks *before* DoRefuel
        P["propulsion/total-fuel-lbs"] = self.contents.sum(1)
        # DoRefuel (FGPropulsion.cpp:772): RefuelRate (f16.xml has none → 6000 lb/min) / 60 · dt, split equally over the
        # tanks with PctFull < 99.99 (PctFull = 100·C/Cap from Calculate); FGTank::Fill caps at the capacity
        pct = 100.0 * self.contents / cap
        notfull = pct < 99.99
        n_nf = notfull.sum(1)
        fill = (6000.0 / 60.0 * dt) / torch.clamp(n_nf, min=1).to(torch.float64)
        filled = torch.minimum(self.contents + fill[:, None], cap.expand_as(self.contents))
        self.contents = torch.where(self.refuel[:, None] & notfull, filled, self.contents)
        for i in range(len(self.tanks)):
            P[tank_prop(i, "contents-lbs")] = self.contents[:, i]
        return P
