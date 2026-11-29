"""Fluctuation-driven check: add the private balanced background (hybrid.run --bg-noise) at several SDs, retune the
gain onto PCs to the rate without the background at gain 1.18 (same protocol, 0-1500 ms), then run 3000 ms with a Vm probe.
    python code/bg_sweep.py OUT sigma[:inh] [sigma[:inh] ...]   (inh: --bg-inh, extra constant inhibition, pA)"""
import json, os, subprocess, sys
import numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
PREP = os.environ.get("PREP", "/home/user/v1/H"); TARGET = 1.378
PCIN = "Pvalb=1.06,Sst=1.04,Htr3a=1.04"; CORR = "experiments/kernel_calibration/results/487661754/calibration.json"
out = os.path.abspath(sys.argv[1]); sigmas = [tuple(float(y) for y in (x + ":0").split(":")[:2]) for x in sys.argv[2:]]

def run(sig, g, tstop, d, extra=(), inh=0.0):
    if not os.path.exists(f"{d}/run.json"):
        subprocess.run([sys.executable, "-m", "circuit.hybrid", "run", "--prep", PREP, "--standard-dir", "Standard", "--gain", f"{g:.4f}",
                        "--pc-to-in-gain", PCIN, "--corr", CORR, "--tstop", str(tstop), "--out", d, "--bg-noise", str(sig), "--bg-inh", str(inh),
                        "--log-every", "500", *extra], cwd=ROOT, check=True, env=dict(os.environ, PYTHONPATH=ROOT, TF_CPP_MIN_LOG_LEVEL="3"))
    return json.load(open(f"{d}/run.json"))["pc_rate_hz"]

for sig, inh in sigmas:
    if sig > 0 or inh > 0:
        TARGET = run(0.0, 1.18, 1500, f"{out}/bg_0/tune_1.1800")
    o = f"{out}/bg_{sig:g}" + (f"_inh{inh:g}" if inh else ""); os.makedirs(o, exist_ok=True); hist = []
    g = 1.18 if sig == 0 and inh == 0 else (1.18 * 0.9 if inh == 0 else 1.18 + inh / 90.0)
    for it in range(7):
        r = run(sig, g, 1500, f"{o}/tune_{g:.4f}", inh=inh); hist.append((g, r)); print(f"[bg {sig}] gain {g:.4f} -> {r:.3f} Hz", flush=True)
        if abs(r / TARGET - 1) < 0.05 or (sig == 0 and inh == 0): break
        lo = [h for h in hist if h[1] < TARGET]; hi = [h for h in hist if h[1] > TARGET]
        if lo and hi:
            a = max(lo); b = min(hi); f = np.clip((np.log(TARGET) - np.log(max(a[1], 1e-3))) / (np.log(b[1]) - np.log(max(a[1], 1e-3))), 0.2, 0.8)
            g = float(np.exp(np.log(a[0]) + f * (np.log(b[0]) - np.log(a[0]))))
        else:
            h = hist[-1]; g = h[0] * float(np.clip((TARGET / max(h[1], 1e-3)) ** 0.3, 0.75, 1.5))
    best = min(hist, key=lambda h: abs(np.log(max(h[1], 1e-3) / TARGET)))
    json.dump(dict(sigma=sig, inh=inh, history=hist, best=best), open(f"{o}/tune.json", "w"), indent=1)
    run(sig, best[0], 3000, f"{o}/final", ("--probe-v", "300"), inh=inh)
print("BG_SWEEP_DONE")
