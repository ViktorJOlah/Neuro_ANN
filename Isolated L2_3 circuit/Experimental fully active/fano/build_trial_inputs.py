"""Per-trial in vivo-like inputs for the Experimental fully active cell (both versions), for Fano and tail tests.

Same edges as invivo/build_inputs.py (every Billeh edge onto a GLIF L2/3 E cell), but the presynaptic spikes
come from the 10 trials of the full GLIF V1 network driven by the measured LGN state + private variability
(experiments/fano_state, DRIVE=private_756029989): V1 spikes from <trials>/t<k>/fullrates/pop_spikes.npz,
LGN from lgn_stimulus/<drive>/spikes.trial_<k>.csv, background from bkg trial k.
Cells: a random sample of central-column (r < 200 um) e23Cux2 cells, so the rate distribution is unbiased.

  python fano/build_trial_inputs.py --v1-point /home/user/v1/v1_point --trials /home/user/v1/private_756029989 \
      --drive private_756029989 --n-cells 24 --out /home/user/v1/active_fano/inputs
Writes <out>/cell_<id>_t<k>.npz (format of invivo/build_inputs.py) and <out>/cells.json (with GLIF counts per trial).
"""
import argparse, json, os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "In vivo constrained", "invivo"))
from build_inputs import node_table, src_class, edges_onto, edge_delays  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--v1-point", required=True); ap.add_argument("--trials", required=True)
ap.add_argument("--drive", required=True); ap.add_argument("--n-trials", type=int, default=10)
ap.add_argument("--n-cells", type=int, default=24); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
nodes = node_table(a.v1_point); net = os.path.join(a.v1_point, "network")
cand = nodes[(nodes.pop_name == "e23Cux2") & (np.hypot(nodes.x, nodes.z) < 200)]
cells = np.sort(np.random.default_rng(a.seed).choice(cand.node_id.values, a.n_cells, replace=False))
d_v1 = edge_delays(os.path.join(net, "v1_v1_edge_types.csv")); d_lgn = edge_delays(os.path.join(net, "lgn_v1_edge_types.csv"))
d_bkg = edge_delays(os.path.join(net, "bkg_v1_edge_types.csv"))
pops = nodes.pop_name.values; eis = nodes.ei.values
E = {}
for tid in cells:
    src, w, et = edges_onto(os.path.join(net, "v1_v1_edges.h5"), "v1_to_v1", int(tid))
    lsrc, lw, let = edges_onto(os.path.join(net, "lgn_v1_edges.h5"), "lgn_to_v1", int(tid))
    bsrc, bw, bet = edges_onto(os.path.join(net, "bkg_v1_edges.h5"), "bkg_to_v1", int(tid))
    E[tid] = dict(src=src, lsrc=lsrc, nb=len(bsrc), cls=np.array([src_class(pops[s]) for s in src] + ["LGN"] * len(lsrc) + ["bkg"] * len(bsrc)),
                  ei=np.array([eis[s] for s in src] + ["e"] * (len(lsrc) + len(bsrc))),
                  w=np.concatenate([w, lw, bw]), d=np.array([d_v1[t] for t in et] + [d_lgn[t] for t in let] + [d_bkg[t] for t in bet], float))
meta = {int(t): dict(glif_counts=[]) for t in cells}
for k in range(a.n_trials):
    ps = np.load(os.path.join(a.trials, f"t{k}", "fullrates", "pop_spikes.npz"))
    ids, ts = ps["node_ids"].astype(int), ps["timestamps"]
    o = np.argsort(ids, kind="stable"); ids, ts = ids[o], ts[o]
    u, st = np.unique(ids, return_index=True); en = np.append(st[1:], len(ids))
    v1 = {int(i): np.sort(ts[s:e]) for i, s, e in zip(u, st, en)}
    lgn = pd.read_csv(os.path.join(a.v1_point, "lgn_stimulus", a.drive, f"spikes.trial_{k}.csv"), sep=" ")
    lgn_by = {kk: np.sort(v.timestamps.values) for kk, v in lgn.groupby("node_ids")}
    bkg_t = np.sort(pd.read_csv(os.path.join(a.v1_point, "bkg_inputs", "bkg_spikes_n1_fr1000_dt0.25", f"spikes.trial_{k}.csv"), sep=" ").timestamps.values)
    z = np.zeros(0)
    for tid in cells:
        e = E[tid]
        sp = [v1.get(int(s), z) for s in e["src"]] + [lgn_by.get(int(s), z) for s in e["lsrc"]] + [bkg_t] * e["nb"]
        off = np.cumsum([0] + [len(s) for s in sp])
        np.savez_compressed(os.path.join(a.out, f"cell_{tid}_t{k}.npz"), src_class=e["cls"], ei=e["ei"], weight_pA=e["w"],
                            delay_ms=e["d"], spikes=np.concatenate(sp), offsets=off)
        g = v1.get(int(tid), z); meta[int(tid)]["glif_counts"].append(int(((g >= 0) & (g < 3000)).sum()))
    print("trial", k, "done", flush=True)
json.dump(dict(cells=[int(t) for t in cells], drive=a.drive, glif=meta), open(os.path.join(a.out, "cells.json"), "w"), indent=1)
