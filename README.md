# gpufdm — JSBSim 1.3.1, batched on the GPU

[![CI](https://github.com/BigBlueW/gpufdm/actions/workflows/ci.yml/badge.svg)](https://github.com/BigBlueW/gpufdm/actions/workflows/ci.yml)

A port of JSBSim's flight dynamics (version 1.3.1) to batched PyTorch: thousands of aircraft of one type step together on
one GPU, with the same numbers JSBSim computes. Made for reinforcement learning, Monte-Carlo studies and parameter sweeps,
where one CPU JSBSim process steps about 1 000 aircraft-frames per second.

## What it does, and what it does not

- Reads the aircraft files bundled with JSBSim 1.3.1 (the F-16 and about fifty others, list below) and steps them in the
  air. Each aircraft takes the four JSBSim commands (aileron, elevator, rudder, throttle; the throttle goes to every
  engine) and exposes the same properties JSBSim does (`position/h-sl-ft`, `velocities/vc-kts`, …).
- **Air only**: no ground forces (no take-off, landing or taxiing), no turbulence, no gas cells (airships, balloons), no
  rotors (helicopters), and a fixed 60 Hz frame.
- It is a simulator core, not an environment: rewards, opponents, observations and training are up to you.
- An element or engine type it does not support stops the load with an error naming it; it never runs with a silently
  wrong model.

## Install

    git clone https://github.com/BigBlueW/gpufdm && cd gpufdm
    pip install torch jsbsim==1.3.1        # torch with CUDA; jsbsim supplies the aircraft files

There is no package to install: run your code from the repository root (or put it on `PYTHONPATH`).

## Quick start

```python
import torch
from gpufdm.reset import FDM            # or GraphedFDM: the whole frame as one CUDA graph (faster)

n = 4096
sim = FDM("cuda")                       # FDM("cuda", aircraft="c172p") for any other supported aircraft
ic = torch.tensor([[0.0, 0.0, 15000.0, 90.0, 340.0]], dtype=torch.float64, device="cuda").repeat(n, 1)
sim.reset(ic)                           # per aircraft: lat_gc_deg, lon_deg, alt_ft, psi_deg, vc_kts
cmd = torch.zeros(n, 4, dtype=torch.float64, device="cuda")
cmd[:, 3] = 0.8                         # aileron, elevator, rudder, throttle (cmd-norm)
for _ in range(600):                    # 10 s at 60 Hz
    sim.step(cmd)
print(sim.P["position/h-sl-ft"][:3], sim.P["velocities/vc-kts"][:3])
```

`sim.reset(ic, mask)` re-initialises only the masked aircraft; the others continue untouched.

## Aircraft

| Group | Aircraft (bit for bit against JSBSim) |
|---|---|
| Turbine engine, direct thrust | 737, 787-8, A320, A4, B747, Concorde, F4N, F80C, MD11, OV10, T37, T38, XB-70, f15, f16, f22, t6texan2 |
| Piston engine + propeller | c172p, c172r, c182, pa28, J3Cub, Camel, B17, Boeing314, Short_S23, wrightFlyer1903, p51d |
| Turboprop | L410, DHC6, pc7, pogo-jsbsim |
| Turbine engine driving a propeller | C130 |
| Rocket (liquid, solid, thrust vectoring) | x24b, X15, J246 |
| No engine (gliders, shuttle, bombs, table test) | SGS, sgs126, sgs233, minisgs, Shuttle, ball, ballx, mk82 |
| Autopilot with waypoint heading / distance (GeographicLib geodesic), noisy sensor | c310, c172x, global5000 |
| Electric engine | no bundled aircraft can fly in JSBSim; checked with c172p and f15 edited to use one |

**Not supported, and why**

| Aircraft | Reason |
|---|---|
| weather-balloon, Submarine_Scout, ZLT-NT | buoyancy: gas cells are not ported |
| ah1s | rotor: not ported (not planned) |
| F450 | brushless DC motor and the accelerometer / gyro / magnetometer components: not ported |
| blank | an empty template: JSBSim itself does not load it |
| fokker50, fokker100, f104, Pterosaur, L17, dr1, paraglider | **cannot be used as a reference**: JSBSim 1.3.1 itself stops at the first frame because the model reads a FlightGear property that does not exist outside FlightGear (`/controls/engines/engine/throttle`, `/sim/model/pushback/position-norm`, `systems/radar/range`, `fcs/flaps-pos-deg` …) or flies off to NaN. gpufdm builds most of them, but nothing proves them, so they are not claimed. |

## Speed

float64, `tools/bench_reset.py` (random initial conditions and commands), 2026-11-30, aircraft-frames per second:

| | aircraft | RTX 5090 (desktop) | RTX 4050 (laptop, 6 GB) |
|---|---|---|---|
| `GraphedFDM`, 131 072 aircraft | F-16 | 13.2 M | — |
| `GraphedFDM`, 65 536 aircraft | F-16 | 7.3 M | — |
| `GraphedFDM`, 65 536 aircraft | c172p | 9.6 M | — |
| `GraphedFDM`, 65 536 aircraft | c310 (waypoint autopilot) | 2.9 M | — |
| `GraphedFDM`, 16 384 aircraft | F-16 | 2.0 M | 1.9 M |
| `FDM` (eager), 4 096 aircraft | F-16 | 0.10 M | 0.12 M |

For comparison, one CPU JSBSim process steps about 880 F-16 aircraft-frames/s (`golden/replay_fdm.py`).

- Use `GraphedFDM` for speed; `FDM` launches every operation from Python and is several times slower.
- Use a big batch: up to about 16 000 aircraft the time per frame is set by launching the operations, not by the GPU, so a
  laptop GPU is as fast as a 5090 there; the 5090 pulls ahead only with tens of thousands of aircraft.
- `diagnostics=True` (the default of `FDM`) also computes every JSBSim property nothing reads and costs about a quarter
  of the speed; `GraphedFDM` leaves it off. Results are the same either way.
- More complex aircraft are slower: the c310's waypoint autopilot adds about 3 000 tensor operations per frame (the F-16's
  whole frame is about 5 000).

## How close to JSBSim

Every supported aircraft was compared with real JSBSim 1.3.1: same initial conditions, random full-range commands, every
property JSBSim publishes that gpufdm writes, every frame. On the CPU with glibc's math functions (`tests/libm_glibc.py`)
they are **bit for bit identical**. On the GPU, CUDA's own sin / cos differ from glibc by 1 ulp on some inputs, so results
agree within tolerance rather than bit for bit. To check an aircraft yourself:

    python tools/vs_jsbsim.py c172p

GitHub Actions runs these comparisons on every push and pull request (unit tests and six aircraft: F-16, c172p, L410,
x24b, c310, ball) and every week on every scenario and variant (`.github/workflows/ci.yml`).

## Known limitations

- Air only, no gas cells, no rotors, fixed 60 Hz (above).
- At most one sensor with noise per aircraft.
- Bit for bit means against JSBSim on the same machine with glibc 2.39 (Ubuntu 24.04). gpufdm follows that glibc's `cbrt`;
  glibc 2.43 (Ubuntu 26.04) computes it differently, so on such a system the waypoint geodesic can differ by 1 ulp from JSBSim.
- `<mod>` with a divisor below 1 kills JSBSim with SIGFPE; gpufdm returns NaN there.
- `<fmod>` and cyclic `clipto` on the CPU are not exact beyond |a/b| ≈ 2^52 (a limit of torch's `fmod`).
- `<function>`s inside an aircraft's `<output>` element are computed by JSBSim's output writer, not the model; gpufdm does
  not write them.

## JSBSim behaviour worth knowing

gpufdm reproduces these because JSBSim does them (details in `docs/DEVELOPMENT.md`):

- Flight-control components take their time step when the model is loaded (1/120 s), so with a 60 Hz frame rate limits,
  PID terms and integrators run at half their nominal rate.
- RunIC runs the flight controls once before there is airspeed, which leaves a small frozen integrator value.
- After fuel runs out, the fuel-flow property freezes at its last value.

## For developers

How the port is built and verified, the speed history and the numerical traps of a bit-exact port are in
`docs/DEVELOPMENT.md`; the F-16 reference trajectories are described in `golden/README.md`.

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
