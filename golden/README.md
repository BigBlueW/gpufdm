# golden: JSBSim 1.3.1 reference trajectories and the comparison tool

The GPU port is correct when, given the same initial condition and the same per-frame commands, it reproduces these
trajectories. Everything here comes from **real CPU JSBSim 1.3.1** (pip package `jsbsim==1.3.1`)
set up by `driver.py` (one aircraft: load, IC, RunIC, engine start, command clamp; below).

These recorded trajectories are for the **F-16**. The other aircraft are compared live against JSBSim instead, property by
property and frame by frame, with `tools/vs_jsbsim.py` and `tools/run_scenarios.py` (see the top-level README).

| file | what |
|---|---|
| `driver.py` | the CPU JSBSim aircraft every tool here uses (and the reset sequence `gpufdm/reset.py` ports) |
| `record.py` | generates the golden runs → `data/*.npz` + `data/manifest.json`; scenarios with a pilot (flight controller, two-aircraft duels) come from a `--plugin` file |
| `replay.py` | replays a golden run's commands open-loop through CPU JSBSim (the reference "candidate"); `--verify-all` checks every golden run is reproduced bit for bit; `--perturb refuel\|dt` makes a wrong candidate on purpose |
| `compare.py` | candidate vs golden: per-channel error over time and the **first frame each channel leaves its tolerance** |

## Aircraft setup (what the port must match)

The setup is `driver.Aircraft.reset` (the golden set in use was recorded by the parent program's aircraft class, whose
sequence `driver.py` writes out; `replay.py --verify-all` through `driver.py` reproduces every run bit for bit):
- `FGFDMExec(None)`, `load_model("f16")`: JSBSim's bundled `aircraft/f16/f16.xml` + `engine/F100-PW-229.xml` + `engine/direct.xml`.
  sha256 values are in `manifest.json`. These files are byte-identical to `ref/jsbsim-1.3.1/`.
- `dt = 1/60`. IC: `ic/lat-gc-deg`, `ic/long-gc-deg`, then **`ic/h-sl-ft` before `ic/vc-kts`** (order matters), `ic/psi-true-deg`, θ = φ = 0, `run_ic()`.
- Engine start: `propulsion/starter_cmd = 1`, **no `propulsion/refuel`** (fuel burns, 3 000 lb at start), `run()` once,
  `propulsion/active_engine = True`, `propulsion/set-running = -1`, then commands (0, 0, 0, 0.8).
- Each frame: write the 4 `fcs/*-cmd-norm` (clamped to [-1, 1] / [0, 1]), then `run()` once.

## Frame convention

- frame 0 = state right after reset (reset already called `run()` once).
- frame k = state after the k-th step.
- `cmd[k]` = the command applied from frame k to k+1, so there are T−1 commands for T frames.

A candidate starts from the frame-0 state (or from the IC plus the same reset sequence), replays `cmd`, and writes its frames.

## npz format (per run; `acN` = ac0, plus ac1 for duels)

| key | shape | |
|---|---|---|
| `acN_names`, `acN_data` | (C,), (T, C) float64 | every JSBSim property that changed during the run (whole catalog, ~310 of 800) |
| `acN_const_names`, `acN_const_values` | (C0,) | properties that never changed (stored once) |
| `acN_cmd` | (T−1, 4) | aileron, elevator, rudder, throttle cmd-norm as applied |
| `acN_Tl2b`, `acN_Tec2b` | (T, 3, 3) | NED→body and ECEF→body DCMs (the quaternion is not exposed by the Python API; these determine it) |
| `acN_Faero`, `acN_Maero` | (T, 3) | `FGAerodynamics::GetForces` (body, lbs), `GetMoments_MRC` (lbs·ft) |
| `acN_ic` | (5,) | lat_deg, lon_deg, alt_ft, psi_deg, vc_kts given to `Aircraft.reset` |
| `meta` | JSON str | scenario, IC, frames, stop reason, jsbsim version, driver commit (`driver_commit`; older runs: the same under another key) |

The properties include everything needed for module-by-module checks:
- atmosphere: `atmosphere/rho-slugs_ft3`, `T-R`, `P-psf`, `a-fps`;
- FCS internals: `fcs/*` including `*-pos-rad` and the f16.xml FCS component outputs;
- aero: every `aero/coefficient/*` term (these are the dimensional force and moment contributions), `aero/qbar-psf`, `alpha`, `beta`, `mach`;
- `forces/*`, `moments/*`;
- engine: `propulsion/engine/{thrust-lbs,n1,n2,fuel-flow-rate-pps}`, tank contents;
- `inertia/*` (weight and inertia change as fuel burns);
- state: `position/*` (lat/lon/h, ECEF, ECI), `attitude/*`, `velocities/{u,v,w,p,q,r,vt,...}`, `accelerations/*`.

A candidate only needs `acN_names` plus `acN_data` for whatever channels it produces (a subset is fine).

## Runs (73; about 720 MB. `golden/data/` is gitignored at the repo root, `manifest.json` included; regenerate with record.py, it is deterministic)

| group | runs |
|---|---|
| zero command (no control, drift) | 5 000 / 15 000 / 30 000 ft (the 5 000 ft run hits the ground at 20 s) |
| level flight (the plugin's n_z/p flight controller holding 1 g, wings level) | 5 000 / 250 kt, 15 000 / 340, 30 000 / 450 |
| steps: aileron ±1, +0.25; elevator ±0.3, −1; rudder +0.5, −1 (3 s step at t = 1 s) | each at the 3 ICs |
| doublets (same axes and amplitudes, 1 s + 1 s) | 15 000 ft / 340 kt |
| throttle idle → mil → AB → idle, 15 s each, level via the flight controller | 3 ICs (n2 53→100 %, thrust −2 200 (ram drag at idle) … 22 200 lbs) |
| high-g turns: 80° bank, 7 g command (5.9 g reached); 85° bank, 9 g command (6.5 g) | 3 ICs; 15 000 ft |
| split-S (7.5 g pull-through) | 20 000 / 340, 30 000 / 300 |
| low-speed high AoA: idle, full aft stick | 15 000 / 250, 25 000 / 250 (α up to 63°, vt down to 85 fps) |
| inverted (roll 180°, hold −1 g) | 20 000 / 340, 30 000 / 300 |
| random piecewise-constant commands (holds 0.5–2 s): 8 full-amplitude, 6 mild from altitude | most end at the 300 ft floor within 20–58 s, which is itself a useful dive and high-speed test |
| closed-loop duels (the driver's two-aircraft DuelSim with rule-based pilots, its standard opening geometry, finite fuel): pursuit_safe × pursuit_safe, seca_safe × pursuit_safe, breaker_safe × seca_safe, pursuit_safe × shadow | seeds 0, 1; 69–300 s; both aircraft recorded |

Runs stop early if h < 300 ft (`meta.stopped = "low_alt"`); the golden has no terrain or ground contact.

## Checks already done

- **Bit-exact reproducibility** (`replay.py data --verify-all`): 73 of 73 runs are reproduced bit for bit from (`acN_ic`, `acN_cmd`) alone, duels included (the two FDMs are independent).
  This matters because (IC, cmd) is exactly what the port will get as input.
- **Uninitialized properties excluded.** `gear/unit*/side_friction_coeff` holds leftover memory while airborne (about 1e-310, different in every process). They were the only channels not reproduced, so they are left out of the recording (`manifest.excluded_uninitialized`).
- **compare.py catches known errors** (split-S 20 000 ft):
  - Unperturbed replay: 0 of 828 channels exceed tolerance.
  - `--perturb refuel`: fuel, weight and inertia fail from frame 1, then vt at 2.3 s and attitude at about 3 s.
  - `--perturb dt` (1/59.9): aero coefficients fail from frame 0.

## The port against the golden (0925)

`replay_fdm.py --fdm gpufdm.reset:FDM` starts every sequence from its IC alone (`reset.py`: RunIC + engine start) and
feeds the recorded commands.

- **CPU, glibc transcendentals (`--glibc --exact`): 81 of 81 aircraft sequences bit for bit on every recorded channel
  the port models, for the whole run** (61 grid/manoeuvre runs up to 60 s, 16 duel aircraft 300 s). This is the
  proof that the arithmetic is ported exactly; ~10 000 aircraft-frames/s at batch 81.
  Rerun on the `multi-aircraft` branch (2026-11-30, `--glibc --exact`): 86 sequences (70 grid/manoeuvre runs, 16 duel
  aircraft), no channel exceeded in any run.
- **CUDA (`reset:GraphedFDM`, default tolerance table)**: CUDA's sin/cos/atan2/pow differ from glibc by 1 ulp in a
  few % of arguments, so the runs drift from frame 1 at the ulp level. No key channel (h, vt, φ/θ/ψ, α, thrust, fuel)
  leaves tolerance in any run. Largest errors:

  | channel | grid runs, 10 s | grid runs, 60 s | duels, max over 300 s |
  |---|---|---|---|
  | h-sl-ft | 3.7e-9 | 1.9e-8 | 8.9e-2 |
  | vt-fps | 6.2e-11 | 1.2e-9 | 2.0e-3 |
  | phi-deg | 2.9e-11 | 7.3e-9 | 6.0e-4 |
  | alpha-deg | 2.3e-12 | 2.2e-11 | 5.8e-5 |
  | thrust-lbs | 1.7e-9 | 1.1e-8 | 4.4e-2 |

  Channels that do leave the table: the trailing-edge flaps in the 15 h5000/v250 sequences (knife edge: the RunIC
  pass compares the IC's own vc, 250 kt ± 1 ulp, with the `vc-kts lt 250` flap switch, so the flap kinematic starts
  one 1/120 s step apart); `flight-path/*` late in duels (catch-all 1e-9 tolerance); and one duel aircraft
  (breaker vs seca, seed 1) whose aero coefficients trip the table from 147 s on. That is plain chaotic drift, not
  a switch: the f16.xml "coefficients" are dimensional (qbar·S·c·…, thousands of lbf / lbf·ft), no channel of that
  aircraft is off by more than 1e-4 of its scale before 164 s, and 1e-4 + 1e-4·|golden| only trips where a
  coefficient passes near zero. Its state stays within 0.09 ft / 2e-3 fps.

## Use

```
OMP_NUM_THREADS=1 nice -n 10 python golden/record.py [--plugin <file.py>] --out golden/data --workers 8
python golden/replay.py golden/data --verify-all
python golden/compare.py golden/data/split_s__h20000_v340.npz cand.npz --channels 'atmosphere/*,fcs/*' --json rep.json
```

- `compare.py` exits 0 if every compared channel stays in tolerance for the whole run.
- Tolerances are a glob table (`DEFAULT_TOL`, first match wins, tol = abs + rel·|golden|). Add your own with `--tol file.json` (list of `[glob, abs, rel]`, tried first).
- Attitude angles are compared modulo 360° / 2π.
- The default tolerances are "a faithful port stays inside this" guesses, not derived bounds. The useful output is the ordering by first exceedance: the earliest channel to leave is usually the module to look at.
- Closed-loop and random runs are chaotic, so any tiny difference eventually grows. For those, judge by time-to-divergence, not by the end state.
