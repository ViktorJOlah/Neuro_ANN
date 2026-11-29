"""One 3 s trial of the Experimental fully active cell with per-trial in vivo-like input (fano/build_trial_inputs.py).

Differs from invivo/run_invivo.py only in that synapse placement depends on the cell, not on the trial: every
edge gets its K_PER_EDGE sites (and the 200 background streams their sites) from an rng seeded with the cell
id, before the trial's spikes are read, so the same cell keeps the same synapses on every trial.

--cond control      NMDA on (the model as fitted)
--cond ampa_only    NMDA blocked (APV) and AMPA conductances multiplied by --ampa-scale, i.e. an AMPA-only cell
                    at a matched mean rate, the analogue of the AMPA-only point-neuron circuit.
  python fano/run_trial.py --version "In vivo constrained" --cell 80733 --trial 0 --cond control --out DIR
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--version", required=True); ap.add_argument("--cell", required=True); ap.add_argument("--trial", type=int, required=True)
ap.add_argument("--cond", default="control", choices=["control", "ampa_only"]); ap.add_argument("--ampa-scale", type=float, default=1.0)
ap.add_argument("--g-mult", type=float, default=1.0, help="multiplies the calibrated excitatory scale (both conditions)")
ap.add_argument("--inputs", default="/home/user/v1/active_fano/inputs"); ap.add_argument("--out", required=True)
a = ap.parse_args()
ROOT = os.path.join(HERE, "..", a.version)
os.chdir(ROOT); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "invivo"))
from model.l23_cell import L23Cell, load_params  # noqa: E402
from run_invivo import zone_pools, zone_for, K_PER_EDGE, N_BKG, T_STOP  # noqa: E402
from neuron import h  # noqa: E402

cal = json.load(open(os.path.join(ROOT, "invivo", "calibration.json")))
g_scale, gi_scale = a.g_mult * cal["g_scale"] * (a.ampa_scale if a.cond == "ampa_only" else 1.0), cal["gi_scale"]
inp = dict(np.load(os.path.join(a.inputs, f"cell_{a.cell}_t{a.trial}.npz")))
cell = L23Cell(load_params())
Z = zone_pools(cell); pick = {k: (p, np.array([s["w"] for s in p]) / sum(s["w"] for s in p)) for k, p in Z.items()}
prng = np.random.default_rng(int(a.cell))          # placement: per cell, identical across trials
trng = np.random.default_rng(1000 * int(a.cell) + a.trial + 7)   # background stream split: per trial
cls, ei, w, dly, sp, off = inp["src_class"], inp["ei"], inp["weight_pA"], inp["delay_ms"], inp["spikes"], inp["offsets"]
keep = []
def add(c, e, wt, d, t, k):
    pool, p = pick[zone_for(c)]
    for _ in range(k):
        s = pool[prng.choice(len(pool), p=p)]
        if e == "e":
            syn = cell.add_synapse(s["sec"], s["x"], g_ampa=g_scale * abs(wt) / k)
        else:
            syn = cell.add_synapse(s["sec"], s["x"], g_ampa=gi_scale * abs(wt) / k, kind="inh")
        if len(t):
            keep.append((cell.drive(syn, None), np.asarray(t, float) + d))
for i in range(len(cls)):
    t = sp[off[i]:off[i + 1]]
    if cls[i] == "bkg":
        lab = trng.integers(N_BKG, size=len(t))
        for j in range(N_BKG):
            add("bkg", "e", w[i], dly[i], t[lab == j], 1)
    else:
        add(cls[i], ei[i], w[i], dly[i], t, K_PER_EDGE)
if a.cond == "ampa_only":
    cell.block("NMDA")
vs = h.Vector(); vs.record(cell.soma[0](0.5)._ref_v, 1.0)
nc = h.NetCon(cell.soma[0](0.5)._ref_v, None, sec=cell.soma[0]); nc.threshold = -10
spk = h.Vector(); nc.record(spk)
t0 = time.time(); cell.init()
for ncs, times in keep:
    for tt in times:
        for n in ncs:
            n.event(tt)
h.continuerun(T_STOP)
os.makedirs(a.out, exist_ok=True)
tag = f"{a.cond}_a{a.ampa_scale:g}_cell{a.cell}_t{a.trial}"
np.savez_compressed(os.path.join(a.out, tag + ".npz"), spikes=np.array(spk), vsoma=np.array(vs, np.float32))
print(json.dumps(dict(tag=tag, n=len(spk), runtime_s=round(time.time() - t0, 1))), flush=True)
