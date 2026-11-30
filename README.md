# gpufdm — JSBSim 1.3.1, batched on the GPU

A port of JSBSim's flight dynamics (version 1.3.1; the F-16 first, now most of the bundled aircraft) to batched PyTorch, so that thousands of aircraft
step together on one GPU — for reinforcement learning, where a single CPU JSBSim process runs about 1–2.5 k steps/s.
**The only correctness standard is the real JSBSim 1.3.1**: every module is checked against it, property by property,
before anything is built on top.

## What it is for, and what it is not

- **For**: stepping many F-16s in parallel on one GPU with JSBSim's own numbers — reinforcement learning, Monte-Carlo
  studies, parameter sweeps. Each aircraft takes the four JSBSim commands (aileron, elevator, rudder, throttle) and
  exposes the same properties JSBSim does (`position/h-sl-ft`, `velocities/vc-kts`, …).
- **Aircraft**: the F-16, and most of the aircraft bundled with JSBSim 1.3.1 (list and status below). The XML
  interpreter reads whatever aircraft file it is given; an element or engine type that is not ported stops the
  load with `NotImplementedError` (or an assertion) naming it, never a silent wrong answer.
- **In the air only**: no ground reactions (a contact's height above the ground is computed, its force is not), no
  turbulence, no buoyancy (gas cells) and no rotors; fixed 60 Hz frame. External forces and moments (`<external_reactions>`) are ported.
- It is a simulator core, not an environment: rewards, opponents, observations and training code are up to the caller.

## Quick start

Needs `torch` (CUDA) and `jsbsim==1.3.1` (for the aircraft files and the load-time property values). Run from the repository root:

```python
import torch
from gpufdm.reset import FDM            # or GraphedFDM: the whole frame as one CUDA graph

n = 4096
sim = FDM("cuda")                       # FDM("cuda", aircraft="f15") for any other supported aircraft
ic = torch.tensor([[0.0, 0.0, 15000.0, 90.0, 340.0]], dtype=torch.float64, device="cuda").repeat(n, 1)
sim.reset(ic)                           # per aircraft: lat_gc_deg, lon_deg, alt_ft, psi_deg, vc_kts
cmd = torch.zeros(n, 4, dtype=torch.float64, device="cuda")
cmd[:, 3] = 0.8                         # aileron, elevator, rudder, throttle (cmd-norm)
for _ in range(600):                    # 10 s at 60 Hz
    sim.step(cmd)
print(sim.P["position/h-sl-ft"][:3], sim.P["velocities/vc-kts"][:3])
```

`sim.reset(ic, mask)` re-initialises only the masked aircraft; the others continue untouched.

## How

- **No hand-copied aerodynamics, flight control or engine tables**: an interpreter for JSBSim's XML reads the same
  `f16.xml` / `F100-PW-229.xml` and turns `<function>` / `<table>` / FCS components into batched tensor operations,
  so the model numbers come from exactly where JSBSim takes them.
- **The C++ parts are ported from the 1.3.1 sources** (`ref/jsbsim-1.3.1/`, reference only, not in this repository):
  standard atmosphere, FGAuxiliary (airspeeds, dynamic pressure, α, β …), FGMassBalance (tanks), the engines
  (FGTurbine, FGPiston, FGTurboProp, FGRocket, FGElectric) and thrusters (FGPropeller, FGNozzle, direct),
  FGPropulsion (feed lists, tank priorities, fuel and oxidizer, steady state), FGExternalReactions,
  FGPropagate / FGAccelerations (equations of motion, integrators, earth model), FGInitialCondition and RunIC.
- **PyTorch float64**; every state is an `[N]` or `[N, k]` tensor. The whole frame can be captured as one CUDA graph.
- Other people's GPU ports without a licence are not read, copied or run; only publicly described ideas are used.

## Modules and how close they are to JSBSim

| Module | File | Against real JSBSim (golden) |
|---|---|---|
| XML function / table interpreter + aerodynamics | `xmlfn.py`, `aerodynamics.py` | 41 coefficients, body forces and moments (MRC and CG) ≤ 3e-16 |
| Flight control system | `fcs.py` | 70 properties, 1200 consecutive frames ≤ 6e-16 |
| Engines, tanks, thrusters | `propulsion.py`, `piston.py`, `turboprop.py`, `rocket.py`, `electric.py` | turbine, piston + propeller, turboprop, liquid and solid rocket + nozzle, electric; every aircraft below bit for bit (property by property, every frame) |
| External reactions, contact heights | `external.py`, `ground.py` | bit for bit |
| Atmosphere | `atmosphere.py` | bit for bit / 1 ulp |
| Auxiliary (airspeeds, α, β, load factor …) | `auxiliary.py` | bit for bit / a few ulp |
| Mass and inertia (with fuel burn) | `massbalance.py` | bit for bit |
| Equations of motion, integrators, earth | `propagate.py`, `accelerations.py`, `inertial.py`, `jsbmath.py` | translational state bit for bit; attitude via the rebuilt quaternion 1e-14 |
| **Whole frame** | `fdm.py` | 81 trajectories taken over at frame 3, closed loop 10 s: altitude 3.7e-9 ft, attitude 1e-13 |
| Initial conditions (FGInitialCondition + SetInitialState) | `ic.py` | 281 ICs bit for bit under glibc math (`tests/test_ic.py --glibc`) |
| RunIC + engine start, masked resets | `reset.py` | every written channel bit for bit under glibc (`tests/test_reset.py --glibc`); closed-loop replay from frame 0 (`golden/replay_fdm.py --fdm gpufdm.reset:FDM`) |
| Whole frame as one CUDA graph | `graphify.py`, `fdm.GraphedFDM`, `reset.GraphedFDM` | bit for bit with eager execution (`tests/test_graph.py`, `tests/test_reset_graph.py`) |

## Aircraft: which ones, and how they were checked

The standard is the same for every aircraft: real JSBSim 1.3.1 on the CPU against gpufdm on the CPU with glibc
transcendentals (`tests/libm_glibc.py`), the same initial conditions and random full-range commands, **every property
JSBSim publishes that gpufdm writes, every frame, compared bit for bit** (`tools/vs_jsbsim.py <aircraft>`). The run stops at
the first differing bit and names the frame and the property. It also lists the properties JSBSim changes that
gpufdm does not write at all, so "identical" never hides a missing output.

| Group | Aircraft (bit for bit against JSBSim) |
|---|---|
| Turbine engine, direct thrust | 737, 787-8, A320, A4, B747, Concorde, F4N, F80C, MD11, OV10, T37, T38, XB-70, f15, f16, f22, t6texan2 |
| Piston engine + propeller | c172p, c172r, c182, pa28, J3Cub, Camel, B17, Boeing314, Short_S23, wrightFlyer1903, p51d |
| Turboprop | L410, DHC6, pc7, pogo-jsbsim |
| Turbine engine driving a propeller | C130 |
| Rocket (liquid, solid, thrust vectoring) | x24b, X15, J246 |
| No engine (gliders, shuttle, bombs) | SGS, sgs126, sgs233, minisgs, Shuttle, ball, mk82 |
| Electric engine | no bundled aircraft can fly in JSBSim; checked with c172p and f15 edited to use one |

Beyond the aircraft files: `tools/variants.py` builds edited copies (every engine option, propeller mode, table form,
function form, failure and fuel case it can think of) and `tools/scenarios.txt` lists 130+ runs (long flights of 300 s,
fuel exhaustion and tank priorities, afterburner on and off, engine start / abort / relight / stall / seize, mixture,
boost, feathering, reverse, magnetos, vacuum, propellant flameout, refuel, fuel dump …). `tools/run_scenarios.py` runs them all.
`gpufdm/probe.py` marks each data-dependent branch and `tools/branch_coverage.py` reports which outcome of which branch
a JSBSim comparison has covered: of the 130 branches, 129 are verified in both directions and 1 is proven unreachable
(`probe.UNREACHABLE` says why). The last full run: 129 scenarios, 129 identical.

**What does not run, and why** (`python tools/coverage.py --jsbsim` prints it for the installed package):

| Aircraft | Reason |
|---|---|
| c310, c172x, global5000 | waypoint / angle flight-control components need GeographicLib's geodesic inverse (not ported yet) |
| weather-balloon, Submarine_Scout, ZLT-NT | buoyancy: gas cells are not ported |
| ah1s | rotor: not ported (not planned) |
| F450 | brushless DC motor and the accelerometer / gyro / magnetometer components: not ported |
| ballx | needs N-dimensional nested tables: not ported yet |
| blank | an empty template: JSBSim itself does not load it |
| fokker50, fokker100, f104, Pterosaur, L17, dr1, paraglider | **cannot be used as a reference**: JSBSim 1.3.1 itself stops at the first frame because the model reads a FlightGear property that does not exist outside FlightGear (`/controls/engines/engine/throttle`, `/sim/model/pushback/position-norm`, `systems/radar/range`, `fcs/flaps-pos-deg` …) or flies off to NaN. gpufdm builds most of them, but nothing proves them, so they are not claimed. |

Engines and thrusters outside this table, and FCS components, XML elements or options the files use that are not ported, stop the
load by name. `position/distance-from-start-{lat,lon,mag}-mt` (a geodesic distance) is the one property JSBSim changes on every
aircraft that gpufdm does not write.

**Known limitations**

- Air only, no gas cells, no rotors; GeographicLib and N-D nested tables not ported yet (above).
- A row whose JSBSim aircraft touches the ground is dropped from the comparison (gpufdm models no ground force).
- `<mod>` with a divisor below 1 kills JSBSim with SIGFPE (below); the port returns NaN instead.
- `<fmod>` and cyclic `clipto` on the CPU are not exact beyond |a/b| ≈ 2^52 (torch's vectorised `fmod`, below).
- The GPU is tolerance-checked, not bit-exact (CUDA's own sin / cos); the CPU with `--glibc` is the proof.
- Sensors with noise draw from JSBSim's random generator and are not ported.

**Speed.** Two sets of numbers, from two versions of the code; read them as that.

*`master` version (F-16 only, one fixed set of kernels), RTX 5090, float64, `tools/bench.py`, 2026-11-10, torch 2.11, one run each:*

| | per frame | 65 536 aircraft | 131 072 aircraft |
|---|---|---|---|
| eager (`FDM`) | ~15 ms (bound by the launch cost of ~1000 kernels) | 4.3 M aircraft-frames/s | — |
| one CUDA graph per frame (`GraphedFDM`) | 7.7–8.5 ms | 8.5 M | **15.4 M aircraft-frames/s ≈ 17 500 × one CPU JSBSim process** |

*`multi-aircraft` branch against `master`, same F-16, same random ICs and commands, laptop RTX 4050 6 GB, float64,
`tools/bench_reset.py`, 300 frames, best of three:*

| | `master` | branch | change |
|---|---|---|---|
| one CUDA graph, 4096 aircraft | 551 k aircraft-frames/s | 459 k | −17 % |
| one CUDA graph, 16 384 aircraft | 1.94 M | 1.61 M | −17 % |
| eager, per frame (CPU launch bound, the same at 4096 and 16 384) | 34 ms | 42 ms | +22 % slower |
| one CUDA graph, 16 384, `diagnostics=True` | 1.94 M | 1.24 M | −36 % |

Why the branch is slower: it runs one generic code path for every aircraft, so each frame issues more, smaller
kernels than the F-16-only version (about 6400 kernels per frame against 5132; 8460 with diagnostics on). Graph mode
scales with the kernel count; eager mode is limited by how fast the CPU can launch them. The
F-16 (one tank priority, no engine functions, fixed detents) does not need most of the generality it pays for (an engine-function pass
for engines without functions, the tank-priority sort, the kinematic detent loops). `diagnostics=False` (the default
of `GraphedFDM`) skips every output that nothing reads: properties the aircraft XML references are always computed,
and `FDM(diagnostics=True)` (the default of `FDM`) keeps the full JSBSim property set. Results are bit for bit the
same either way (checked on CPU against JSBSim, and on the GPU against `master`: 15 flight properties bit for bit,
GPU vs CPU ≤ 5e-13).

TODO before the multi-aircraft code replaces the F-16-only version: win the speed back by specialising at load time
per aircraft (skip the tank sort when there is one priority, do not build engine functions that do not exist, fix the
number of kinematic detents at load and run them as direct operations), staying bit for bit identical.

The CPU reference is 880 aircraft-frames/s for one JSBSim process stepping the same aircraft
(`golden/replay_fdm.py`).

**Two numerical traps** (`tests/scan_scalar_div.py` finds them): torch computes `scalar / tensor` as
`reciprocal(t) * s` (two roundings), and on CUDA `tensor / scalar` as `t * (1/s)` (e.g. `/ 0.3048` is 1 ulp off for
36 % of the values). Always use `jsbmath.rdiv` / `jsbmath.div`. What remains comes from CUDA's sin / cos etc. (1 ulp
on about a tenth of the inputs), so **the port is proven bit for bit on the CPU with `--glibc`** (torch's
transcendentals routed through glibc, `tests/libm_glibc.py`) **and checked with tolerances on the GPU**.
`jsbmath.np_dot3` / `np_matmul3` / `np_matvec3` / `fma` reproduce numpy's (OpenBLAS) FMA order exactly, for callers
that must match numpy code bit for bit.

## JSBSim behaviour found while porting (any program using the same load sequence sees it)

- **FCS component dt is fixed at model load** (`FGFCSComponent` reads `GetChannelDeltaT()` in its constructor, when
  it is still JSBSim's default 1/120 s); a later `set_dt(1/60)` does not reach them. Rate limits, PID derivative and
  integral all use 1/120: **the surfaces move at half their nominal rate**.
- **RunIC runs the FCS once before there is any airspeed**: the pitch PID's trigger is open, it integrates one step
  (6.25e-6) and is then frozen for the rest of the run.
- **`propulsion/set-running = -1` advances the engine to steady state** (`GetSteadyState`, dt 0.5 s, up to 6000
  steps); the fuel-flow properties are not updated during it.
- **After fuel exhaustion the fuel-flow property freezes** (only `CalcFuelNeed` writes it, and it is skipped when
  starved); the internal fuel flow still decays to 0.
- **The attitude quaternion is not renormalised**: below an error of 1e-10 JSBSim skips Normalize, so every rotation
  matrix carries the |q|² factor; the port must not normalise "for cleanliness".
- **The IC leaves a steady wind of ~1e-13 fps** (the residue of solving for vc-kts), so α differs at the 1e-11 level.
- **`<mod>` with a divisor that truncates to 0 kills JSBSim** (`static_cast<int>(a) % static_cast<int>(b)`: SIGFPE,
  the whole process exits) whenever |b| < 1; |a| or |b| beyond the int range is undefined behaviour too. The port
  returns NaN there; `tests/test_xmlfn_jsbsim.py` keeps its inputs out of that range.
- **Known limitation, torch on the CPU**: the vectorised `torch.fmod` computes a − trunc(a/b)·b and returns NaN once
  |a/b| exceeds about 2^52 (C `fmod` and CUDA are exact), so `<fmod>` and cyclic `clipto` are not exact there.

## Validation

1. **Module level** (`tests/`): take one frame of real JSBSim properties as input, run only one module, compare its
   outputs (e.g. same α, β, Mach, surfaces → aerodynamic coefficients and moments). A module that fails is not built on.
2. **Trajectory level** (`golden/`): frame-by-frame trajectories recorded from real JSBSim (open-loop command
   schedules and closed-loop two-aircraft runs), compared channel by channel over time; `golden/README.md`.

The CPU JSBSim aircraft is `golden/driver.py`: the load sequence, the IC writes, RunIC, the engine start and the
command clamp, written out — what `gpufdm/ic.py` and `gpufdm/reset.py` port, and what `golden/record.py`,
`golden/replay.py`, `tests/test_ic.py` and `golden/replay_fdm.py --fdm golden.replay_fdm:JSBSimFDM` fly. The recorded
data are JSBSim's own outputs; scenarios that need a pilot (a flight controller, two-aircraft duels) come from a
`golden/record.py --plugin` file supplied by the program that uses gpufdm.
`golden/data/` and `ref/` are not in git.

    python tests/test_reset.py --glibc                                                 # CPU, glibc libm: bit for bit
    python golden/replay_fdm.py --fdm gpufdm.reset:FDM --runs '*' --out /tmp/replay    # CUDA: tolerance report
    python tools/bench.py

## Citing JSBSim

gpufdm is a port of JSBSim. If you use it in research, please cite JSBSim:

```bibtex
@article{Berndt:Coconnier:DeMarco:McLeod:2026,
  author = {Berndt, Jon S. and Coconnier, Bertrand and {De~Marco}, Agostino and McLeod, Sean},
  title = {JSBSim, An Open Source Flight Dynamics Software Library},
  journal = {Journal of Open Source Software},
  publisher = {The Open Journal},
  year = {2026},
  volume = {11},
  number = {126},
  pages = {11129},
  doi = {10.21105/joss.11129},
  url = {https://doi.org/10.21105/joss.11129},
}
```

## Licence

JSBSim is LGPL-2.1; this port is a derived work and is published under the LGPL-2.1 (see `LICENSE`). `f16.xml` itself is marked GPL,
so it is **not copied into this repository**: it is read at run time from the installed jsbsim package
(`gpufdm/model.py`).
