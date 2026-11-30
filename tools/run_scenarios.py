"""Run tools/scenarios.txt (and tools/variants.py) through tools/vs_jsbsim.py in parallel, then the coverage report.

    python tools/run_scenarios.py --out ~/gpufdm_runs/2026-11-30 [--jobs 12] [--only base_,fuel] [--no-variants]

Writes <out>/<tag>.log and <tag>.json (probe) per scenario, <out>/summary.txt (one line per run: identical /
first difference / error, ground contacts) and <out>/coverage.txt (tools/branch_coverage.py over the identical runs).
"""
import argparse
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def result(log):
    lines = open(log).read().splitlines() if os.path.exists(log) else []
    res = [ln.strip() for ln in lines if ln.startswith("  identical") or ln.startswith("  FIRST")]
    contact = [ln.strip() for ln in lines if "ground contact" in ln]
    head = [ln for ln in lines if " ICs, " in ln]
    if res:
        return res[0], (head[0].split(": ", 1)[1] if head else ""), (contact[0] if contact else "")
    return "ERROR " + (lines[-1][:120] if lines else "no output"), "", ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--only", default=None, help="comma-separated tag prefixes")
    ap.add_argument("--no-variants", action="store_true")
    a = ap.parse_args()
    out = os.path.abspath(os.path.expanduser(a.out))   # absolute: the runs are started with cwd=out
    os.makedirs(out, exist_ok=True)
    runs = []
    for ln in open(os.path.join(HERE, "scenarios.txt")):
        ln = ln.split("#")[0].split()
        if ln and (not a.only or any(ln[0].startswith(p) for p in a.only.split(","))):
            runs.append(ln)
    procs = []
    for tag, *args in runs:
        cmd = [sys.executable, os.path.join(HERE, "vs_jsbsim.py")] + args + ["--probe", os.path.join(out, tag + ".json")]
        while sum(p.poll() is None for _, p in procs) >= a.jobs:
            next(p for _, p in procs if p.poll() is None).wait()
        procs.append((tag, subprocess.Popen(cmd, cwd=out, stdout=open(os.path.join(out, tag + ".log"), "w"),
                                            stderr=subprocess.STDOUT)))
    if not a.no_variants:
        procs.append(("variants", subprocess.Popen(
            [sys.executable, os.path.join(HERE, "variants.py"), "--out", out, "--jobs", "4", "--frames", "900"],
            cwd=out, stdout=open(os.path.join(out, "variants.log"), "w"), stderr=subprocess.STDOUT)))
    for _, p in procs:
        p.wait()
    tags = [r[0] for r in runs] + ([] if a.no_variants else
                                   [os.path.basename(f)[:-4] for f in glob.glob(os.path.join(out, "*.log"))
                                    if os.path.basename(f)[:-4] not in {r[0] for r in runs} | {"variants"}])
    lines, ok = [], []
    for t in tags:
        r, head, contact = result(os.path.join(out, t + ".log"))
        if r == "identical":
            ok.append(os.path.join(out, t + ".json"))
        lines.append(f"{t:20s} {r[:110]}  [{head}]" + (f"  {contact}" if contact else ""))
    fcs = subprocess.run([sys.executable, os.path.join(ROOT, "tests", "test_fcs_components_jsbsim.py"),
                          "--probe", os.path.join(out, "fcs_components.json")], capture_output=True, text=True)
    lines.append(f"{'fcs_components':20s} " + ("identical" if "ALL PASSED" in fcs.stdout else "FAILED") +
                 "  [tests/test_fcs_components_jsbsim.py: every FCS component type vs JSBSim]")
    if "ALL PASSED" in fcs.stdout:
        ok.append(os.path.join(out, "fcs_components.json"))
    open(os.path.join(out, "summary.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    cov = subprocess.run([sys.executable, os.path.join(HERE, "branch_coverage.py")] + ok, capture_output=True, text=True)
    open(os.path.join(out, "coverage.txt"), "w").write(cov.stdout + cov.stderr)
    print(cov.stdout.splitlines()[0] if cov.stdout else cov.stderr[-500:])
    bad = [ln for ln in lines if ln.split()[1:2] != ["identical"]]
    n_ident = len(lines) - len(bad)
    if not a.no_variants and len(tags) == len(runs):
        bad.append("variants: no variant ran (see variants.log)")
    if cov.returncode != 0:
        bad.append("branch_coverage.py failed: " + cov.stderr.strip().splitlines()[-1] if cov.stderr.strip() else "branch_coverage.py failed")
    print(f"{len(lines)} runs, {n_ident} identical")
    if bad:
        print("NOT IDENTICAL OR NOT RUN:\n" + "\n".join(bad))
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
