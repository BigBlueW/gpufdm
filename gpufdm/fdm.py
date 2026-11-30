"""One JSBSim 1.3.1 frame for a batch of F-16s: the models in FGFDMExec order, sharing one property dict P.

    sim = FDM(device, n)
    sim.seed_from_golden(G, k0)      # G: {name: [T, n] tensor} golden sequences; start at frame k0 (>= 3)
    for k in ...:
        sim.step(cmd)                # cmd [n, 4]: aileron, elevator, rudder, throttle (cmd-norm, already clamped)
        sim.P[...]                   # every property of the new frame

Because all models read and write the same P in JSBSim's order, "previous frame" inputs come for free:
the FCS reads the auxiliary values written last frame, propagate uses last frame's accelerations, and so on.

Order (FGFDMExec enum): Propagate, Input, Inertial, Atmosphere, Winds, FCS, MassBalance, Auxiliary, Propulsion,
Aerodynamics, GroundReactions (none in the air), ExternalReactions / BuoyantForces (none), Aircraft, Accelerations.
Winds: the steady wind stays at whatever the IC left in P (JSBSim leaves ~1e-13 fps there when it resolves vc).
"""
import torch

from gpufdm import accelerations, atmosphere, auxiliary, inertial, massbalance, propagate
from gpufdm import jsbmath as JM
from gpufdm.aerodynamics import Aerodynamics
from gpufdm.external import ExternalReactions
from gpufdm.fcs import FCS
from gpufdm.ground import GroundReactions
from gpufdm.model import load_aircraft
from gpufdm.props import indexed
from gpufdm.propulsion import Propulsion, tank_prop

DT = 1.0 / 60.0
CMD = ("fcs/aileron-cmd-norm", "fcs/elevator-cmd-norm", "fcs/rudder-cmd-norm", "fcs/throttle-cmd-norm")
PQRI = [f"velocities/{a}i-rad_sec" for a in "pqr"]
VI = [f"velocities/eci-{a}-fps" for a in "xyz"]
UVWIDOT = [f"accelerations/{a}idot-ft_sec2" for a in "uvw"]
PID_INPUT = {"fcs/roll-rate-pid": "fcs/roll-trim-error", "fcs/g-load-pid": "fcs/pitch-trim-error",
             "fcs/yaw-load-pid": "fcs/yaw-trim-error"}


def write_cmd(P, cmd, n_engines):
    """cmd [n, 4] → the FCS command properties; the throttle goes to every engine (golden/driver.py)."""
    for i, n in enumerate(CMD[:3]):
        P[n] = cmd[:, i]
    for e in range(max(n_engines, 1)):
        P[indexed(CMD[3], e)] = cmd[:, 3]


def rebuild_quat(M):
    """q from M = quat_T(q) with |q| != 1 (JSBSim renormalises only when ||q| - 1| >= 1e-10). See tests/test_propagate."""
    ss = sum(M[i][j] * M[i][j] for i in range(3) for j in range(3))
    n = torch.sqrt(JM.div(ss, 3.0))
    d = [n + M[0][0] + M[1][1] + M[2][2], n + M[0][0] - M[1][1] - M[2][2],
         n - M[0][0] + M[1][1] - M[2][2], n - M[0][0] - M[1][1] + M[2][2]]
    a, b, c = M[1][2] - M[2][1], M[2][0] - M[0][2], M[0][1] - M[1][0]
    e, f, g = M[0][1] + M[1][0], M[0][2] + M[2][0], M[1][2] + M[2][1]
    idx = torch.stack(d).argmax(0)
    s = [0.5 * torch.sqrt(x.clamp_min(0.0)) for x in d]
    c0 = [s[0], a / (4 * s[0]), b / (4 * s[0]), c / (4 * s[0])]
    c1 = [a / (4 * s[1]), s[1], e / (4 * s[1]), f / (4 * s[1])]
    c2 = [b / (4 * s[2]), e / (4 * s[2]), s[2], g / (4 * s[2])]
    c3 = [c / (4 * s[3]), f / (4 * s[3]), g / (4 * s[3]), s[3]]
    return [torch.where(idx == 0, c0[k], torch.where(idx == 1, c1[k], torch.where(idx == 2, c2[k], c3[k])))
            for k in range(4)]


def runic_pitch_integrator(theta0=0.0, phi0=0.0):
    """The g-load PID integrator after RunIC, frozen for the rest of the flight (its trigger closes once airspeed
    exists). RunIC runs the FCS once with no airspeed and no load factor yet: the PID input is
    elevator-scheduler (0) + pitch-rate-norm (0) - g-load-norm, g-load-norm = 0.02 * (0 - cos θ cos φ), and AB2's first
    step integrates 1.5 × that with the load-time FCS dt (1/120). The driver resets with θ = φ = 0 → 6.25e-6."""
    import math
    x0 = -0.020 * (0.0 - math.cos(theta0) * math.cos(phi0))
    return 0.0250 * (1.0 / 120.0) * (1.5 * x0)


class FDM:
    DIAGNOSTICS = True       # GraphedFDM: False

    def __init__(self, device="cpu", n=None, aircraft="f16", diagnostics=None):
        """diagnostics: also compute the properties no other model reads (contact heights above ground, orbital
        parameters, inertial/NED speeds, terrain, VRP and from-start positions: ~40% of the kernels of an F-16
        frame). Default True here (every property JSBSim has is compared by tests/tools), False for GraphedFDM
        (the training speed path). Off: those properties keep their reset values and are listed in .unmodeled —
        except the ones the aircraft's own XML reads (a function, a system input), which are always computed."""
        self.diagnostics = self.DIAGNOSTICS if diagnostics is None else diagnostics
        self.device = device
        self.aircraft = aircraft
        self.ac = load_aircraft(aircraft)
        root = self.ac.root
        self.fcs = FCS(self.ac)
        self.prop = Propulsion(self.ac, device=device)
        self.n_engines = len(self.ac.engines)
        self.mb = massbalance.MassBalance(massbalance.Config(root, self.prop.tanks))
        self.aero = Aerodynamics(root, device=device)
        self.ext = ExternalReactions(root, device=device)
        self.ground = GroundReactions(root)
        self.P = {}
        from gpufdm.reset import referenced_properties
        needed = referenced_properties(self.ac)
        self.want = lambda names: self.diagnostics or any(n in needed for n in names)

    # ------------------------------------------------------------------ seeding
    def seed_from_golden(self, G, k0, Tec2b=None):
        """Start from golden frame k0 (needs k0 >= 2 for the AB3 history). G[name] is [T, n].
        Hidden state rebuilt: ECI quaternion (from Tec2b and epa, |q| != 1 kept), AB2/AB3 histories, FCS PID
        history and the frozen pitch integrator, engine internal fuel flow and afterburner flag.
        The ECI quaternion comes back to ~1e-12, so a golden-seeded run is not bit-exact; RunIC is."""
        assert k0 >= 2
        P = {n: v[k0].clone() for n, v in G.items()}
        from gpufdm.reset import loaded_template               # properties the golden does not record (system
        like = next(iter(P.values()))                         # inputs such as /sim/... nodes): post-load values
        for n, v in loaded_template(self.aircraft).items():
            if n not in P:
                P[n] = torch.full_like(like, v)
        for i in range(3):
            P[f"_prop/vel_h1[{i}]"] = G[VI[i]][k0 - 1].clone()
            P[f"_prop/vel_h2[{i}]"] = G[VI[i]][k0 - 2].clone()
            P[f"_prop/acc_h1[{i}]"] = G[UVWIDOT[i]][k0 - 1].clone()
        epa = P["position/epa-rad"]
        ce, se, z, o = torch.cos(epa), torch.sin(epa), torch.zeros_like(epa), torch.ones_like(epa)
        Ti2ec = [[ce, se, z], [-se, ce, z], [z, z, o]]
        Tb = [[Tec2b[k0][:, i, j] for j in range(3)] for i in range(3)]
        q = rebuild_quat(JM.mm(Tb, Ti2ec))
        qd = JM.quat_qdot(q, [P[n] for n in PQRI])
        for k in range(4):
            P[f"_prop/q[{k}]"], P[f"_prop/qdot[{k}]"] = q[k], qd[k]
        mass = P["inertia/mass-slugs"]
        for a in "xyz":
            P[f"_acc/body-accel-{a}"] = P[f"forces/fb{a}-total-lbs"] * (1.0 / mass)

        self.fcs.reset(P["velocities/vt-fps"])
        for pid, inp in PID_INPUT.items():
            self.fcs.set_pid_state(pid, P[inp])
        self.fcs.set_pid_state("fcs/g-load-pid", P["fcs/pitch-trim-error"],
                               torch.full_like(P["fcs/pitch-trim-error"], runic_pitch_integrator()))
        self.prop.reset_from(P)
        # mid-flight: the internal fuel flow equals the property while fuel remains; afterburner = throttle pos > 1
        for e in self.prop.engines:
            e.aug = P[e.thr_cmd] > 1.0
            e.ff = P[e.p["fuel-flow-rate-pps"]] * 3600.0
        self.P = P

    # ------------------------------------------------------------------ property writes
    def set_property(self, name, value, rows=None):
        """Write a property between frames, with the side effects JSBSim's tied setter has (engine starter,
        cutoff, stall/seize flags, injection, refuel, fuel dump, tank contents ...). value: float or [n] tensor;
        rows: [n] bool (default all)."""
        from gpufdm.props import canon
        name = canon(name)
        like = next(iter(self.P.values()))
        v = value.to(like) if torch.is_tensor(value) else torch.full_like(like, float(value))
        rows = torch.ones_like(like, dtype=torch.bool) if rows is None else rows.to(like.device)
        self.prop.set_property(self.P, name, v, rows)
        old = self.P.get(name, torch.zeros_like(like))
        self.P[name] = torch.where(rows, v, old)
        for t in self.prop.tanks:                                     # SetContents caps at the capacity
            if name == tank_prop(t.i, "contents-lbs"):
                self.P[name] = self.prop.contents[:, t.i]

    # ------------------------------------------------------------------ one frame
    def step(self, cmd):
        P = self.P
        write_cmd(P, cmd, self.n_engines)
        if "simulation/sim-time-sec" in P:                     # FGFDMExec::IncrTime, before the models run: a
            P["simulation/sim-time-sec"] = P["simulation/sim-time-sec"] + DT   # function of the time sees the new one
        if "simulation/frame" in P:
            P["simulation/frame"] = P["simulation/frame"] + 1.0
        propagate.step(P, DT, want=self.want)
        inertial.step(P)
        atmosphere.step(P)
        self.fcs.step(P, DT)
        self.mb.step(P)
        auxiliary.step(P, want=self.want)
        self.prop.step(P, DT)
        self.aero.step(P)
        if self.want(self.ground.names):
            self.ground.step(P)
        self.ext.step(P)
        accelerations.aircraft_step(P)
        accelerations.step(P)
        return P


class GraphedFDM(FDM):
    DIAGNOSTICS = False
    """FDM whose whole frame is one CUDA graph: after capture, step() is a copy of the command plus one replay.

    CUDA graphs replay fixed memory addresses, so every piece of state (the property dict and the module
    attributes the next frame reads) lives in a static buffer; the captured frame ends by copying its new
    values back into those buffers. Results are identical to FDM.step (tests/test_graph.py checks bit for bit).
    """

    def _module_state(self):
        refs = list(self.fcs.state_refs())
        refs += list(self.prop.state_refs())
        return refs

    def capture(self, cmd):
        """Call after seeding. Leaves the simulation state exactly as it was before the call."""
        refs = self._module_state()
        saved_P = {k: v.clone() for k, v in self.P.items()}
        saved_A = [getattr(o, a).clone() for o, a in refs]
        self.static_cmd = cmd.clone()
        # warm-up on a side stream (required before capture); also creates every property the frame writes
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                FDM.step(self, self.static_cmd)
        torch.cuda.current_stream().wait_stream(s)
        # static buffers = the state before warm-up (+ zero buffers for properties the frame creates)
        bufP = {k: v.clone() for k, v in self.P.items()}
        for k, v in saved_P.items():
            bufP[k].copy_(v)
        bufA = [getattr(o, a).clone() for o, a in refs]
        for b, v in zip(bufA, saved_A):
            b.copy_(v)
        self.P = dict(bufP)
        for (o, a), b in zip(refs, bufA):
            setattr(o, a, b)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            FDM.step(self, self.static_cmd)
            # A new value may BE another buffer (propagate shifts its AB3 history: new vel_h2 is the old vel_h1
            # tensor), so snapshot aliased values before writing any buffer back.
            buf_ids = {id(b) for b in bufP.values()} | {id(b) for b in bufA}
            outP = {k: (v.clone() if id(v) in buf_ids else v) for k, v in self.P.items()
                    if k in bufP and v is not bufP[k]}
            outA = []
            for (o, a), b in zip(refs, bufA):
                v = getattr(o, a)
                if v is not b:
                    outA.append((b, v.clone() if id(v) in buf_ids else v))
            for k, v in outP.items():
                bufP[k].copy_(v)
            for b, v in outA:
                b.copy_(v)
        new = set(self.P) - set(bufP)
        assert not new, f"properties created only during capture: {sorted(new)[:5]}"
        self.P = bufP
        for (o, a), b in zip(refs, bufA):
            setattr(o, a, b)
        self.graph = g

    def step(self, cmd):
        self.static_cmd.copy_(cmd)
        self.graph.replay()
        return self.P
