"""All runs for the active-cell Fano/tail test (both versions), --jobs in parallel.
1) control: every cell x trial.  2) AMPA-only: bisect --ampa-scale on trial 0 until the mean rate over cells
matches control trial 0 (5%), then every cell x trial at that scale.  Writes <out>/<version>/... and ampa_scale.json.
  python fano/run_all.py --out /home/user/v1/active_fano --jobs 3
"""
import argparse, glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--jobs", type=int, default=3)
ap.add_argument("--versions", nargs="+", default=["In vivo constrained", "In vitro constrained"]); ap.add_argument("--n-trials", type=int, default=10)
ap.add_argument("--target-rate", type=float, default=None, help="Hz over 0-3 s, mean over cells on trial 0: bisect --g-mult for control first")
a = ap.parse_args()
cells = json.load(open(os.path.join(a.out, "inputs", "cells.json")))["cells"]

GM = {}
def one(v, c, k, cond, s):
    gm = GM.get(v, 1.0); sfx = "" if gm == 1.0 else f"_g{gm:g}"
    d = os.path.join(a.out, v.split()[1], (cond if cond == "control" else f"ampa_{s:g}") + sfx)
    f = os.path.join(d, f"{cond}_a{s:g}_cell{c}_t{k}.npz")
    if not os.path.exists(f):
        subprocess.run([sys.executable, os.path.join(HERE, "run_trial.py"), "--version", v, "--cell", str(c), "--trial", str(k),
                        "--cond", cond, "--ampa-scale", str(s), "--g-mult", str(gm), "--inputs", os.path.join(a.out, "inputs"), "--out", d],
                       check=True, capture_output=True)
    return len(np.load(f)["spikes"])

def batch(jobs):
    with ThreadPoolExecutor(a.jobs) as ex:
        return list(ex.map(lambda j: one(*j), jobs))

for v in a.versions:
    if a.target_rate:
        tg = a.target_rate * 3.0; lo = hi = None; g = 0.9
        for it in range(10):
            GM[v] = g = float(f"{g:.4g}"); mm = float(np.mean(batch([(v, c, 0, "control", 1.0) for c in cells])))
            print(v, "g_mult", g, "control mean count", mm, "target", tg, flush=True)
            if abs(mm - tg) <= 0.05 * tg: break
            if mm < tg: lo = g
            else: hi = g
            g = g * 1.05 if hi is None else (g / 1.05 if lo is None else np.sqrt(lo * hi))
    ctrl = batch([(v, c, k, "control", 1.0) for k in range(a.n_trials) for c in cells])
    target = np.mean(ctrl[:len(cells)])
    print(v, "control mean count trial0", target, "all", np.mean(ctrl), flush=True)
    calf = os.path.join(a.out, v.split()[1], f"ampa_scale{GM.get(v, 1.0):g}.json".replace("scale1.json", "scale.json"))
    cal = json.load(open(calf)) if os.path.exists(calf) else dict(target=float(target), tried={})
    lo, hi, s = None, None, 3.0
    for (ss, m) in sorted((float(k), x) for k, x in cal["tried"].items()):
        if m < target: lo = ss
        elif hi is None: hi = ss
    if lo or hi: s = (lo * 1.5 if hi is None else hi / 1.5) if not (lo and hi) else np.sqrt(lo * hi)
    for it in range(10):
        s = float(f"{s:.4g}")
        m = float(np.mean(batch([(v, c, 0, "ampa_only", s) for c in cells])))
        cal["tried"][f"{s:g}"] = m; json.dump(cal, open(calf, "w"), indent=1)
        print(v, "ampa scale", s, "mean count", m, "target", target, flush=True)
        if abs(m - target) <= 0.05 * target: break
        if m < target: lo = s
        else: hi = s
        s = s * 1.5 if hi is None else (s / 1.5 if lo is None else np.sqrt(lo * hi))
    cal["chosen"] = s; json.dump(cal, open(calf, "w"), indent=1)
    batch([(v, c, k, "ampa_only", s) for k in range(a.n_trials) for c in cells])
    print(v, "done", flush=True)
print("ACTIVE_FANO_DONE", flush=True)
