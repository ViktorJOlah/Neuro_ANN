"""fig_active_fano.png from summary.json (fano/analyze.py). python fano/plot.py"""
import json, os
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); S = json.load(open(f"{H}/summary.json"))
sets = [("GLIF", "GLIF (same cells, same trials)", "#888888"),
        ("in vivo version\nAMPA only", "vivo ampa_4.066_g0.925", "#9ecae1"), ("in vivo version\nNMDA on", "vivo control_g0.925", "#08519c"),
        ("in vitro version\nAMPA only", "vitro ampa_4.277_g0.9335", "#fdae6b"), ("in vitro version\nNMDA on", "vitro control_g0.9335", "#d94801")]
ref = dict(fano_median=(2.26, 2.69), top10_share=(0.50, 0.50), cv_rate=(None, None))
fig, ax = plt.subplots(1, 4, figsize=(16, 4))
for j, (m, lab) in enumerate([("fano_median", "median Fano (2 s counts)"), ("top10_share", "top-10% share of spikes"), ("cv_rate", "CV of rates across cells")]):
    a = ax[j]; a.bar(range(len(sets)), [S[k][m] for _, k, _ in sets], color=[c for *_, c in sets])
    a.set_xticks(range(len(sets))); a.set_xticklabels([n for n, *_ in sets], fontsize=7); a.set_title(lab)
    if ref[m][0]: a.axhspan(*sorted(ref[m]), color="k", alpha=0.15); a.axhline(ref[m][0], color="k", ls="--", lw=1, label="in vivo L2/3")
    if j == 0: a.legend(fontsize=8)
a = ax[3]
for n, k, c in sets:
    r = np.sort(S[k]["rate_per_cell"])[::-1]; a.plot(np.arange(1, len(r) + 1), r, "o-", color=c, ms=3, label=n.replace("\n", " "))
a.set_xlabel("cell rank"); a.set_ylabel("rate, 1-3 s (Hz)"); a.set_title("rate distribution (24 cells)"); a.legend(fontsize=7)
fig.suptitle("Experimental fully active cell on 24 Billeh L2/3 cells' inputs x 10 trials (state + private LGN), near in vivo mean rate")
fig.tight_layout(); fig.savefig(f"{H}/fig_active_fano.png", dpi=130)
