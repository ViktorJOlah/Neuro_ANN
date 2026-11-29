"""Rate vs Fano across L2/3 cells: in vivo (L2/3 RS, still trials; private Fano = Fano - shared gain var * mean count,
shared var per session from state_gain.py) vs model (10 trials, 1-3 s counts). Mean-driven cells get more regular
as they fire more; fluctuation-driven cells stay near or above Poisson.
    python code/rate_vs_fano.py units.csv state_gain.json -> results/rate_vs_fano.json, fig_rate_vs_fano.png"""
import json, os, sys
import numpy as np, pandas as pd, h5py
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(H)))
from circuit.hybrid import _read_spikes  # noqa: E402
V1 = "/home/user/v1"
u = pd.read_csv(sys.argv[1]); s = json.load(open(sys.argv[2]))
sv = {int(k): v["L2/3"]["shared_var_trial"] for k, v in s.items() if "L2/3" in v and v["L2/3"].get("shared_var_trial") is not None}
g = u[(u.area == "VISp") & (u.layer == "L2/3") & u.rs & (u.mean_count >= 1)].dropna(subset=["fano_still"]).copy()
g["fp"] = g.fano_still - g.session.map(sv).fillna(np.nanmedian(list(sv.values()))) * g.mean_count
pc = h5py.File(f"{V1}/H/ids.h5")["pc_to_l23"][()]
def counts(p):
    i, t = _read_spikes(p, "l23"); m = (t >= 1000) & (t < 3000)
    return np.bincount(i[m], minlength=65949)[:65949][pc]
sets = {"ANN-PC, Poisson LGN": [f"{V1}/K/standard_inadj3/spikes.h5"] + [f"{V1}/trials/t{k}/hyb/spikes.h5" for k in range(1, 10)],
        "ANN-PC, state + private LGN": [f"{V1}/private_756029989/t{k}/hyb/spikes.h5" for k in range(10)],
        "GLIF, state + private LGN": [f"{V1}/private_756029989/t{k}/streams/l23_reference_spikes.h5" for k in range(10)]}
res = {"in vivo L2/3 RS, still": dict(n=len(g), spearman_rate_fano=float(spearmanr(g.mean_count, g.fano_still)[0]),
                                       spearman_rate_private_fano=float(spearmanr(g.mean_count, g.fp)[0]))}
q = np.quantile(g.mean_count, [0, .2, .4, .6, .8, 1])
res["in vivo L2/3 RS, still"]["by_rate_quintile"] = {"fano": g.groupby(pd.cut(g.mean_count, q, include_lowest=True)).fano_still.median().tolist(),
                                                     "private_fano": g.groupby(pd.cut(g.mean_count, q, include_lowest=True)).fp.median().tolist(),
                                                     "mean_count_median": g.groupby(pd.cut(g.mean_count, q, include_lowest=True)).mean_count.median().tolist()}
top = g.mean_count >= g.mean_count.quantile(.9)
res["in vivo L2/3 RS, still"].update(top10_private_fano=float(g.fp[top].median()), rest_private_fano=float(g.fp[~top].median()))
fig, ax = plt.subplots(figsize=(6.5, 4), constrained_layout=True)
ax.plot(res["in vivo L2/3 RS, still"]["by_rate_quintile"]["mean_count_median"], res["in vivo L2/3 RS, still"]["by_rate_quintile"]["private_fano"], "o-", color="#222", lw=2, label="in vivo, private Fano (still)")
for (k, fl), c in zip(sets.items(), ("#9cc0f0", "#123f8c", "#707070")):
    C = np.stack([counts(f) for f in fl]); mu = C.mean(0); a = mu >= 1; ff = C.var(0, ddof=1)[a] / mu[a]; m = mu[a]
    qq = np.quantile(m, [0, .2, .4, .6, .8, 1]); b = np.clip(np.searchsorted(qq, m, side="right") - 1, 0, 4)
    med = [float(np.median(ff[b == i])) for i in range(5)]; mc = [float(np.median(m[b == i])) for i in range(5)]
    t = m >= np.quantile(m, .9)
    res[k] = dict(n=int(a.sum()), spearman_rate_fano=float(spearmanr(m, ff)[0]), by_rate_quintile=dict(fano=med, mean_count_median=mc),
                  top10_fano=float(np.median(ff[t])), rest_fano=float(np.median(ff[~t])))
    ax.plot(mc, med, "o-", color=c, lw=2, label=k)
ax.axhline(1, color="#888", ls="--", lw=1); ax.set_xscale("log"); ax.set_xlabel("mean spike count per trial (2 s)"); ax.set_ylabel("median Fano")
ax.legend(frameon=False, fontsize=8); ax.spines[["top", "right"]].set_visible(False); ax.set_title("Rate vs trial-to-trial variability, L2/3", loc="left", fontsize=10)
fig.savefig(f"{H}/results/fig_rate_vs_fano.png", dpi=150)
json.dump(res, open(f"{H}/results/rate_vs_fano.json", "w"), indent=1)
print(json.dumps(res, indent=1))
