"""Measured LGN state drive plus measured private LGN variability (no free parameters).

Private trial-to-trial gain variance of each in vivo LGd unit, from still trials (< 1 cm/s, so the state part is
mostly gone): sigma_p^2 = max(0, (Fano_still - 1) / mean_count - var_shared), var_shared = 0.21^2 (LGd shared gain,
state_gain.py). Units with >= 10 still trials and mean count >= 1. Each Billeh LGN node gets a sigma_p^2 drawn from
that empirical distribution, and on trial k its rate is scaled by g_state_k * g_ik, g_ik ~ Gamma(mean 1, var
sigma_p^2), independent across nodes and trials. A doubly stochastic Poisson train like this has count Fano
1 + sigma_p^2 * mean, which is what was measured. Trains: pool of the 10 Billeh LGN trials thinned with p = G/10
(G clipped at 10).
usage: make_private_drive.py units.csv state_drive_dir lgn_dir out_dir [seed]
"""
import sys, os, json
import numpy as np, pandas as pd
units, sdir, lgn_dir, out = sys.argv[1:5]
rng = np.random.default_rng(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
u = pd.read_csv(units)
u = u[(u.area == "LGd") & (u.mean_count >= 1) & u.fano_still.notna() & (u.n_still >= 10)]
VAR_SHARED = 0.21 ** 2
sp_emp = np.clip((u.fano_still - 1) / u.mean_count - VAR_SHARED, 0, None).values
g_state = np.array(json.load(open(os.path.join(sdir, "drive.json")))["gains"])
pool = pd.concat([pd.read_csv(os.path.join(lgn_dir, f"spikes.trial_{k}.csv"), sep=" ") for k in range(10)], ignore_index=True)
nodes = np.unique(pool.node_ids); nmax = nodes.max() + 1
sp = np.zeros(nmax); sp[nodes] = rng.choice(sp_emp, len(nodes))
os.makedirs(out, exist_ok=True); clipped = []
for k, gs in enumerate(g_state):
    g = np.ones(nmax); m = sp > 0
    g[m] = rng.gamma(1 / sp[m], sp[m])
    G = gs * g; clipped.append(float((G > 10).mean())); G = np.minimum(G, 10)
    keep = rng.random(len(pool)) < G[pool.node_ids.values] / 10
    pool[keep].sort_values(["node_ids", "timestamps"]).to_csv(os.path.join(out, f"spikes.trial_{k}.csv"), sep=" ", index=False)
json.dump(dict(state_drive=os.path.basename(os.path.normpath(sdir)), gains=g_state.tolist(), n_invivo_units=int(len(u)),
               sigma_p2_percentiles_10_50_90=np.percentile(sp_emp, [10, 50, 90]).tolist(), frac_zero=float((sp_emp == 0).mean()),
               frac_clipped=clipped), open(os.path.join(out, "drive.json"), "w"), indent=1)
np.save(os.path.join(out, "sigma_p2_per_node.npy"), sp)
print(len(u), np.percentile(sp_emp, [10, 50, 90]).round(3), max(clipped))
