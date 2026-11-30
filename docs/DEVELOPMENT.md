# gpufdm — notes for development

How the port is built and checked, and how its speed got where it is. Someone who only uses gpufdm needs the top-level
README; this file is for changing it.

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

## Verification beyond the aircraft files

Beyond the aircraft files: `tools/variants.py` builds edited copies (every engine option, propeller mode, table form,
function form, failure and fuel case it can think of) and `tools/scenarios.txt` lists 103 runs (long flights of 300 s,
fuel exhaustion and tank priorities, afterburner on and off, engine start / abort / relight / stall / seize, mixture,
boost, feathering, reverse, magnetos, vacuum, propellant flameout, refuel, fuel dump …). `tools/run_scenarios.py` runs them all.
`gpufdm/probe.py` marks each data-dependent branch and `tools/branch_coverage.py` reports which outcome of which branch
a JSBSim comparison has covered: of the 148 branches, 146 are verified in both directions and 2 are proven unreachable
(`probe.UNREACHABLE` says why). The last full run (scenarios + variants): 143 runs, 143 identical (the geodesic branches are covered by `tests/test_geodesic.py` as well).

## Geodesics and random numbers

**Geodesics.** `gpufdm/geodesic.py` is `Geodesic::Inverse` of the GeographicLib that JSBSim 1.3.1 ships (distance and both
azimuths between two points on the ellipsoid; order-6 series, Newton iteration with bracketing, the astroid start for
near-antipodal points). It feeds `position/distance-from-start-{lat,lon,mag}-mt` and the `waypoint_heading` /
`waypoint_distance` flight-control components. `tests/test_geodesic.py` compares it with JSBSim's own `Geodesic.cpp`
(compiled with g++): bit for bit on millions of pairs — random, short, near-antipodal, same meridian, equator, poles, equal
points, longitudes outside ±180 — on JSBSim's earth, a sphere, WGS84 in metres and ellipsoids with flattening up to 0.99.
Not ported: the direct problem, geodesic lines, area, prolate ellipsoids. Cost: a heading and a distance component with the same inputs (as in `systems/GNCUtilities.xml`) share one geodesic, about
3000 tensor ops per frame (the c310 is 7 602 ops per frame in all, the F-16 5 025); a long line needs Newton iterations, and inside a
CUDA graph the iteration count is fixed at 20, enough for every one of 120 000 adversarial pairs; `Geodesic.unfinished` flags rows that would need more.

**Random numbers.** A `<sensor>` with `<noise>` draws from JSBSim's generator (`std::default_random_engine` seed 0 with
libstdc++'s uniform / normal distributions); every JSBSim instance starts from the same seed, so `gpufdm/rng.py` precomputes
that sequence (`tests/test_rng.py` checks it against JSBSim sensors bit for bit). Supported: one noisy sensor per aircraft
(several would interleave their draws in the order they run).

## Speed history

**Speed.** Two sets of numbers, from two versions of the code; read them as that.

*The F-16-only version (commit `60d4ecc`, before the multi-aircraft work; one fixed set of kernels), RTX 5090, float64, `tools/bench.py`, 2026-11-10, torch 2.11, one run each:*

| | per frame | 65 536 aircraft | 131 072 aircraft |
|---|---|---|---|
| eager (`FDM`) | ~15 ms (bound by the launch cost of ~1000 kernels) | 4.3 M aircraft-frames/s | — |
| one CUDA graph per frame (`GraphedFDM`) | 7.7–8.5 ms | 8.5 M | **15.4 M aircraft-frames/s ≈ 17 500 × one CPU JSBSim process** |

*Current code against that F-16-only version (`60d4ecc`), same F-16, same random ICs and commands, laptop RTX 4050 6 GB, float64,
`tools/bench_reset.py`, 300 frames, best of three:*

| | F-16-only (`60d4ecc`) | current | change |
|---|---|---|---|
| one CUDA graph, 4096 aircraft | 555 k aircraft-frames/s | 567 k | +2 % |
| one CUDA graph, 16 384 aircraft | 1.939 M | 1.937 M | ±0 % |
| eager, per frame (CPU launch bound, the same at 4096 and 16 384) | 33.6 ms | 32.7 ms | 3 % faster |
| one CUDA graph, 16 384, `diagnostics=True` | 1.939 M | 1.43 M | −26 % |

Tensor operations per frame (`tools/count_ops.py`, a stand-in for the kernel count): F-16-only version 5128, current 5025
(7000 with diagnostics on). An earlier state of the multi-aircraft work (6473 operations) was 17 % slower in graph mode and 22 % slower
in eager mode; what won it back, without changing a bit of the results: the kinematic flight-control component runs only
as many masked passes as it has detent intervals (one for the usual two-detent actuator, not three) with its rates and tables
computed at load (`tests/test_kinematic.py` checks it against the plain port of the C++ loop, bit for bit, on random detents,
times, steps and outputs), and the expressions that only feed the branch-coverage probe are no longer evaluated when the probe is off.
`diagnostics=False` (the default of `GraphedFDM`) skips every output that nothing reads: properties the aircraft XML references
are always computed, and `FDM(diagnostics=True)` (the default of `FDM`) keeps the full JSBSim property set. Results are bit for
bit the same either way (checked on CPU against JSBSim, and the CUDA graph against eager execution, `tests/test_graph_aircraft.py`).

The CPU reference is 880 aircraft-frames/s for one JSBSim process stepping the same aircraft
(`golden/replay_fdm.py`).

*Same RTX 5090, 2026-11-30, `tools/bench_reset.py --graph`, the F-16-only version (`60d4ecc`) against the current code side by
side: 16 384 aircraft 1.93 M vs 1.96 M, 65 536 aircraft 7.20 M vs 7.26 M, 131 072 aircraft 13.33 M vs 13.23 M aircraft-frames/s
(the same). The 15.4 M above came from `tools/bench.py`, a different benchmark (golden initial conditions and commands).*

## Numerical traps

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

## Continuous integration

`.github/workflows/ci.yml`, on GitHub's Ubuntu 24.04 runners (CPU only, glibc 2.39; torch 2.11.0 CPU build, numpy 2.5.5, jsbsim 1.3.1).
The runners are pinned to 24.04: on `ubuntu-latest` (Ubuntu 26.04, glibc 2.43) `tests/test_geodesic.py` failed on 2026-11-30 —
glibc's own `cbrt` differs from the 2.39 algorithm that `geodesic._cbrt` ports in 39 739 of 200 000 inputs, and about a fifth of
the geodesic pairs then differ by 1 ulp (the same with torch's kernels pinned to AVX2, so not a CPU-dispatch effect).

- **quick** (every push to master, every pull request; about 3 minutes locally): `test_xmlfn_jsbsim`, `test_fcs_components_jsbsim`,
  `test_kinematic`, `test_rng`, `test_gear_up`, and `tools/vs_jsbsim.py` on f16, c172p, L410, x24b, c310, ball.
- **full** (weekly and on demand): downloads the JSBSim 1.3.1 sources into `ref/` for `tests/test_geodesic.py`, then
  `tools/run_scenarios.py` (every scenario and variant; it exits non-zero if any run is not identical). `summary.txt` and
  `coverage.txt` are kept as the run's artifact.
- **Not in CI**: tests that read `golden/data/` (not in git: `test_reset`, `test_ic`, `test_propulsion`, `test_closed_loop`, and the
  module tests built on `tests/goldenpairs.py`), the GPU tests (`test_graph*`, `test_reset_graph`), and `test_npblas`, which
  reproduces one machine's OpenBLAS FMA order and fails on others (it fails on the laptop it was not written on).
