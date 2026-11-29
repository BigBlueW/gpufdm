"""Merge gpufdm.probe outcome files (tools/vs_jsbsim.py --probe) and list what real JSBSim has verified.

    python tools/branch_coverage.py runs/*.json [--md out.md]

For every branch the sources declare (probe.hit names): which outcomes (taken / not taken) occurred in at least one
vs_jsbsim run that matched JSBSim, and which never did. A file whose run did not match is ignored: pass only the
probe files of identical runs.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from gpufdm import probe  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--md")
    a = ap.parse_args()
    seen, where = {}, {}
    for fn in a.files:
        for k, v in json.load(open(fn)).items():
            seen.setdefault(k, set()).update(v)
            if True in v:
                where.setdefault(k, []).append(os.path.basename(fn).rsplit(".", 1)[0])
    names = sorted(probe.declared() | set(seen))
    taken = [n for n in names if True in seen.get(n, set())]
    never = [n for n in names if True not in seen.get(n, set()) and n not in probe.UNREACHABLE]
    unreach = [n for n in names if True not in seen.get(n, set()) and n in probe.UNREACHABLE]
    lines = [f"{len(taken)} / {len(names)} branches taken in at least one run identical to JSBSim; "
             f"{len(unreach)} unreachable (reason below); {len(never)} not verified", ""]
    for n in taken:
        w = where.get(n, [])
        lines.append(f"  ok     {n:38s} {len(w):3d} runs, e.g. {', '.join(w[:3])}")
    lines.append("")
    for n in unreach:
        lines.append(f"  UNREACHABLE  {n}: {probe.UNREACHABLE[n]}")
    for n in never:
        lines.append(f"  NEVER  {n}")
    print("\n".join(lines))
    if a.md:
        open(a.md, "w").write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
