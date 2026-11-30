"""gpufdm vs real JSBSim 1.3.1 for any aircraft: same reset, same commands, every property every frame.

    python tools/vs_jsbsim.py f15                         # CPU, glibc transcendentals: bit for bit
    python tools/vs_jsbsim.py T38 --n 6 --frames 600 --alt 5000:25000 --vc 200:400 --gear-up
    python tools/vs_jsbsim.py c172p --libm                # torch's own libm: report errors instead of bits

Each IC is reset in CPU JSBSim through golden/driver.py (load, IC, RunIC, [gear up], starter frame, set-running)
and flown with random in-range commands (aileron, elevator, rudder, throttle to every engine), changed every
--hold frames; gpufdm.reset.FDM runs all ICs as one batch. Compared: every property in JSBSim's catalog that gpufdm
writes. The run stops at the first difference and names the frame, the property and how many ICs differ; the
model execution order (Propagate ... Accelerations) makes the first differing property point at the module.

Also reported: properties JSBSim changes during the run that gpufdm does not write at all (not modelled), so
"identical" never hides a missing output.

Scenarios: --set prop=value (written right after load, e.g. a tank's contents to run out of fuel), --event
frame:prop=value (written before that frame's step on both sides, e.g. propulsion/cutoff_cmd, an engine's stalled
flag, propulsion/fuel_dump), --throttle-set 0,1 (throttle drawn from these values), --elevator-bias,
--probe out.json (gpufdm.probe: which branch outcomes the run exercised; tools/branch_coverage.py merges them).
"""
import argparse
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "golden"))


def _range(s):
    a, b = s.split(":")
    return float(a), float(b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("aircraft")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--frames", type=int, default=600)
    ap.add_argument("--hold", type=int, default=30, help="frames between command changes")
    ap.add_argument("--alt", type=_range, default=(5000.0, 25000.0))
    ap.add_argument("--vc", type=_range, default=(200.0, 400.0), help="calibrated airspeed range, kts")
    ap.add_argument("--amp", type=float, default=1.0, help="command amplitude (aileron, elevator, rudder)")
    ap.add_argument("--gear-up", action="store_true")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--libm", action="store_true", help="torch's own libm (no glibc patch): report relative errors")
    ap.add_argument("--keep-going", action="store_true", help="do not stop at the first difference")
    ap.add_argument("--set", action="append", default=[], metavar="PROP=VALUE")
    ap.add_argument("--event", action="append", default=[], metavar="FRAME:PROP=VALUE")
    ap.add_argument("--throttle-set", default=None, help="comma-separated throttle values to draw from")
    ap.add_argument("--elevator-bias", type=float, default=0.0, help="added to the random elevator command")
    ap.add_argument("--rand-prop", action="store_true",
                    help="every --hold frames also draw the mixture, the propeller advance (RPM governor) and the "
                         "feather command of every engine (fcs/{mixture,advance,feather}-cmd-norm[i])")
    ap.add_argument("--rand-wp", action="store_true",
                    help="every 10 x --hold frames draw a waypoint per IC (guidance/target_wp_{latitude,longitude}_rad: "
                         "anywhere, near the aircraft, or near its antipode) for the waypoint FCS components")
    ap.add_argument("--refuel", action="store_true")
    ap.add_argument("--no-starter-frame", action="store_true",
                    help="reset without the starter frame: set-running while the engines are still in tpTrim")
    ap.add_argument("--probe", default=None, help="write the branch outcomes seen to this json file")
    a = ap.parse_args()
    overrides = {kv.split("=")[0]: float(kv.split("=")[1]) for kv in a.set}
    events = {}
    for ev in a.event:
        fr, kv = ev.split(":", 1)
        events.setdefault(int(fr), []).append((kv.split("=")[0], float(kv.split("=")[1])))
    if a.probe:
        from gpufdm import probe
        probe.ON = True
    if not a.libm:
        import libm_glibc
        libm_glibc.patch_torch()
    import driver as D
    from gpufdm.reset import FDM

    rng = np.random.default_rng(a.seed)
    ics = [(rng.uniform(-60, 60), rng.uniform(-180, 180), rng.uniform(*a.alt), rng.uniform(0, 360), rng.uniform(*a.vc))
           for _ in range(a.n)]
    cmds = np.zeros((a.frames, a.n, 4))
    for k in range(0, a.frames, a.hold):
        thr = (rng.choice([float(x) for x in a.throttle_set.split(",")], a.n) if a.throttle_set
               else rng.uniform(0, 1, a.n))
        cmds[k:k + a.hold] = np.stack([a.amp * rng.uniform(-1, 1, a.n),
                                       np.clip(a.amp * rng.uniform(-1, 1, a.n) + a.elevator_bias, -1, 1),
                                       a.amp * rng.uniform(-1, 1, a.n), thr], 1)
    cpu = []
    for ic in ics:
        ac = D.Aircraft(aircraft=a.aircraft)
        ac.reset(*ic, gear_up=a.gear_up, refuel=a.refuel, overrides=overrides, starter_frame=not a.no_starter_frame)
        cpu.append(ac)
    sim = FDM("cpu", aircraft=a.aircraft)
    sim.reset(torch.tensor(ics, dtype=torch.float64), gear_up=a.gear_up, overrides=overrides,
              starter_frame=not a.no_starter_frame,
              refuel=torch.full((a.n,), a.refuel) if a.refuel else None)
    catalog = {ln.split(" ")[0] for ln in cpu[0].fdm.query_property_catalog("").splitlines() if ln.strip()}
    from gpufdm.props import canon
    catalog = {canon(n): n for n in catalog}
    names = sorted(n for n in sim.P if n in catalog and n not in sim.unmodeled)
    others = sorted(n for n in catalog if n not in names)
    first = {n: np.array([ac.fdm[catalog[n]] for ac in cpu]) for n in others}
    changed = set()
    driven = set()                                       # properties this harness writes itself (--rand-prop)
    worst = {}
    bad = None
    # gpufdm flies in the air only: a row whose JSBSim aircraft touches the ground (any gear/contact force) is
    # dropped from the comparison from that frame on
    # (weight on wheels already moves the position: FGMassBalance nudges it when the CG shifts)
    gear = [n for n in ("forces/fbx-gear-lbs", "forces/fby-gear-lbs", "forces/fbz-gear-lbs", "gear/wow") if n in catalog]
    gear += [n for n in catalog if n.endswith("/WOW")]
    alive = torch.ones(a.n, dtype=torch.bool)
    contact_at = {}
    for k in range(a.frames + 1):
        for i, ac in enumerate(cpu):
            if alive[i] and any(ac.fdm[catalog[n]] != 0.0 for n in gear):
                alive[i] = False
                contact_at[i] = k
        if not bool(alive.any()):
            break
        for n in others:
            if n not in changed:
                v = np.array([ac.fdm[catalog[n]] for ac in cpu])
                if not np.array_equal(v, first[n], equal_nan=True):
                    changed.add(n)
        for n in names:
            g = sim.P[n].to(torch.float64)
            w = torch.tensor([ac.fdm[catalog[n]] for ac in cpu], dtype=torch.float64)
            same = (g == w) | (torch.isnan(g) & torch.isnan(w)) | ~alive
            if a.libm:
                rel = float(((g - w).abs() / w.abs().clamp_min(1e-12)).nan_to_num(0.0)[alive].max())
                if rel > worst.get(n, (0.0, 0))[0]:
                    worst[n] = (rel, k)
            elif not bool(same.all()) and (bad is None or bad_frame == k):
                j = int(torch.nonzero(~same)[0])
                if bad is None:
                    bad, bad_frame, all_bad = (f"frame {k}: {n} differs in {int((~same).sum())} / {a.n} ICs "
                                               f"(e.g. IC {j}: JSBSim {float(w[j])!r}, gpufdm {float(g[j])!r})"), k, []
                rel = float((g[j] - w[j]).abs() / w[j].abs().clamp_min(1e-300))
                all_bad.append((n, j, rel))
        if (bad is not None and not a.keep_going) or k == a.frames:
            break
        for name, val in events.get(k, []):
            for ac in cpu:
                ac.fdm[name] = val
            sim.set_property(name, val)
        if a.rand_prop and k % a.hold == 0:
            from gpufdm.props import indexed
            rp = np.random.default_rng(a.seed + 1000 + k)
            for e in range(len(sim.prop.engines)):
                for leaf, draw in (("mixture-cmd-norm", lambda: rp.uniform(0.25, 1.0, a.n)),
                                   ("advance-cmd-norm", lambda: rp.uniform(0.0, 1.0, a.n)),
                                   ("feather-cmd-norm", lambda: rp.choice([0.0, 0.0, 0.0, 1.0], a.n))):
                    name = indexed("fcs/" + leaf, e)
                    driven.add(canon(name))
                    vals = draw()
                    for ac, v in zip(cpu, vals):
                        ac.fdm[name] = float(v)
                    sim.set_property(name, torch.tensor(vals, dtype=torch.float64))
        if a.rand_wp and k % (10 * a.hold) == 0:
            rw = np.random.default_rng(a.seed + 2000 + k)
            lat0 = np.array([ac.fdm["position/lat-geod-rad"] for ac in cpu])
            lon0 = np.array([ac.fdm["position/long-gc-rad"] for ac in cpu])
            kind = rw.integers(0, 3, a.n)
            tl = np.where(kind == 0, rw.uniform(-1.5, 1.5, a.n),
                          np.where(kind == 1, lat0 + rw.uniform(-0.2, 0.2, a.n), -lat0 + rw.uniform(-0.01, 0.01, a.n)))
            tn = np.where(kind == 0, rw.uniform(-np.pi, np.pi, a.n),
                          np.where(kind == 1, lon0 + rw.uniform(-0.2, 0.2, a.n), lon0 + np.pi + rw.uniform(-0.01, 0.01, a.n)))
            tl = np.clip(tl, -np.pi / 2, np.pi / 2)
            for name, vals in (("guidance/target_wp_latitude_rad", tl), ("guidance/target_wp_longitude_rad", tn)):
                driven.add(canon(name))
                for ac, v in zip(cpu, vals):
                    ac.fdm[name] = float(v)
                sim.set_property(name, torch.tensor(vals, dtype=torch.float64))
        for i, ac in enumerate(cpu):
            ac.command(cmds[k, i])
            ac.step()
        sim.step(torch.tensor(cmds[k], dtype=torch.float64))
    print(f"{a.aircraft}: {a.n} ICs, {k} frames compared, {len(names)} properties gpufdm writes")
    if contact_at:
        print(f"  ground contact in JSBSim (row dropped from then on): " +
              ", ".join(f"IC {i} at frame {f}" for i, f in sorted(contact_at.items())))
    if a.libm:
        top = sorted(worst.items(), key=lambda kv: -kv[1][0])[:15]
        print("  largest relative errors:")
        for n, (e, kk) in top:
            print(f"    {e:.2e}  {n}  (frame {kk})")
    else:
        print("  " + ("identical" if bad is None else "FIRST DIFFERENCE " + bad))
        if bad is not None:
            print(f"  all {len(all_bad)} properties differing at that frame (IC, relative error):")
            for n, j, rel in sorted(all_bad, key=lambda t: t[2])[:40]:
                print(f"    {n:44s} IC {j}  {rel:.2e}")
    if a.probe:
        import json
        from gpufdm import probe
        json.dump({k: sorted(v) for k, v in probe.SEEN.items()}, open(a.probe, "w"))
    # <function>s inside the aircraft's <output> elements are computed by JSBSim's output model when it writes its file
    # (at the output rate, while it is enabled), not by a flight-dynamics model: stale between writes, so not compared
    from gpufdm.model import load_aircraft
    outfn = {canon(f.get("name")) for o in load_aircraft(a.aircraft).root.findall("output")
             for f in o.findall("function") if f.get("name")}
    if changed & outfn:
        print(f"  not compared (functions of the <output> element, written when JSBSim writes its output): {sorted(changed & outfn)}")
    unmod = sorted(changed - outfn - driven - {canon(n) for evs in events.values() for n, _ in evs})    # written by us
    print(f"  not modelled but changing in JSBSim: {len(unmod)}" + (f": {unmod}" if unmod else ""))
    sys.exit(0 if (bad is None and not unmod) else 1)


if __name__ == "__main__":
    main()
