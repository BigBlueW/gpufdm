"""FCS module vs golden, stepped frame by frame (the FCS has state: PID history, kinematic positions).

    python tests/test_fcs.py [--cuda] [--frames 1200]

Batch = golden runs (each run is one batch element), first `--frames` frames.
Model order inside one JSBSim frame (FGFDMExec enum): Propagate, Input, Inertial, Atmosphere, Winds, FCS, ...,
Auxiliary, ..., Accelerations. So at frame k the FCS reads
  - propagate state (attitude, body velocities u/v/w) of frame k,
  - auxiliary / acceleration outputs (airspeeds, alpha, p/q/r-aero, n-pilot) of frame k-1,
  - the commands applied for frame k.
FCS state is initialised from golden frame 0 (all component outputs are properties; PID history = the PID input
at frame 0; the integrators never run in flight because the f16 PIDs are triggered off above 5–20 kt).
"""
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

from gpufdm.fcs import FCS  # noqa: E402
from gpufdm.golden_io import runs  # noqa: E402
from gpufdm.model import f16_root  # noqa: E402

PROPAGATE = ("attitude/", "velocities/u-fps", "velocities/v-fps", "velocities/w-fps", "position/")


def load_sequences(T, with_files=False):
    seqs, names, files = [], None, []
    for p in runs():
        z = np.load(p, allow_pickle=False)
        for a in ("ac0", "ac1"):
            if f"{a}_names" not in z.files or z[f"{a}_data"].shape[0] < T:
                continue
            nm = [str(x) for x in z[f"{a}_names"]]
            d = dict(zip(nm, z[f"{a}_data"][:T].T))
            for n, v in zip(z[f"{a}_const_names"], z[f"{a}_const_values"]):
                d[str(n)] = np.full(T, v)
            seqs.append(d)
            files.append(os.path.basename(p))
            names = set(d) if names is None else names & set(d)
    G = {n: np.stack([s[n] for s in seqs], 1) for n in sorted(names)}               # [T, R]
    return (G, len(seqs), files) if with_files else (G, len(seqs))


def main():
    dev = "cuda" if "--cuda" in sys.argv and torch.cuda.is_available() else "cpu"
    T = int(sys.argv[sys.argv.index("--frames") + 1]) if "--frames" in sys.argv else 1200
    G, R = load_sequences(T)
    G = {k: torch.as_tensor(v, dtype=torch.float64, device=dev) for k, v in G.items()}
    fcs = FCS(f16_root())            # components keep JSBSim's load-time dt (1/120), see fcs.py
    owned = set()
    for c in fcs.components:
        owned.add(c.name)
        owned.update(c.outputs)
    owned &= set(G)
    print(f"{R} runs × {T} frames on {dev}; {len(owned)} FCS-owned properties compared")

    P = {k: v[0].clone() for k, v in G.items()}
    fcs.reset(P["velocities/vt-fps"])
    for pid, inp in (("fcs/roll-rate-pid", "fcs/roll-trim-error"), ("fcs/g-load-pid", "fcs/pitch-trim-error"),
                     ("fcs/yaw-load-pid", "fcs/yaw-trim-error")):
        fcs.set_pid_state(pid, G[inp][0])
    # RunIC runs the FCS once before the airspeed exists (trigger 0 → one AB2 step with input +0.02, from the
    # gravity correction), then the trigger closes and the pitch integrator stays frozen (6.25e-6 for θ = φ = 0).
    from gpufdm.fdm import runic_pitch_integrator
    fcs.set_pid_state("fcs/g-load-pid", G["fcs/pitch-trim-error"][0],
                      torch.full_like(G["fcs/pitch-trim-error"][0], runic_pitch_integrator()))

    worst = {k: 0.0 for k in owned}
    first_bad = {}
    for k in range(1, T):
        for n, v in G.items():
            if n in owned:
                continue
            if n.startswith(PROPAGATE) or n.startswith("fcs/") or n.startswith("atmosphere/"):
                P[n] = v[k]
            else:
                P[n] = v[k - 1]
        fcs.step(P)
        for n in owned:
            g = G[n][k]
            e = float((P[n] - g).abs().max() / max(float(g.abs().max()), 1e-6))
            if e > worst[n]:
                worst[n] = e
            if e > 1e-9 and n not in first_bad:
                first_bad[n] = k
    top = sorted(worst.items(), key=lambda kv: -kv[1])[:8]
    for n, e in top:
        print(f"  {e:.2e}  {n}" + (f"   (first > 1e-9 at frame {first_bad[n]})" if n in first_bad else ""))
    assert not first_bad, sorted(first_bad.items(), key=lambda kv: kv[1])[:5]
    print("ok")


if __name__ == "__main__":
    main()
