"""Fano, rate spread and burst share of the active cell (NMDA on vs AMPA-only at matched rate) vs GLIF, same cells and trials.
1-3 s counts (as in experiments/fano_state). python fano/analyze.py /home/user/v1/active_fano -> <out>/summary.json"""
import glob, json, os, sys
import numpy as np
D = sys.argv[1]; m = json.load(open(f"{D}/inputs/cells.json")); cells = m["cells"]; K = 10
A, B = 1000, 3000

def stats(C, bursts=None):
    mu = C.mean(1); act = mu >= 1; ff = C.var(1, ddof=1)[act] / mu[act]
    r = np.sort(mu)[::-1] / 2
    o = dict(mean_rate=float(mu.mean() / 2), fano_median=float(np.median(ff)) if act.any() else None, n_fano=int(act.sum()),
             top10_share=float(r[:max(1, len(r) // 10)].sum() / r.sum()), cv_rate=float(r.std() / r.mean()), max_rate=float(r[0]),
             silent=float((mu == 0).mean()),
             spearman_rate_fano=float(np.corrcoef(np.argsort(np.argsort(mu[act])), np.argsort(np.argsort(ff)))[0, 1]) if act.sum() > 3 else None,
             fano_per_cell=[None if not a else float(f) for a, f in zip(act, np.where(act, C.var(1, ddof=1) / np.maximum(mu, 1e-9), 0))],
             rate_per_cell=(mu / 2).tolist())
    if bursts is not None:
        o["burst_spike_share"] = float(bursts[0] / max(bursts[1], 1))
    return o

ps = [np.load(f"/home/user/v1/private_756029989/t{k}/fullrates/pop_spikes.npz") for k in range(K)]
G = np.array([[((p["node_ids"] == c) & (p["timestamps"] >= A) & (p["timestamps"] < B)).sum() for p in ps] for c in cells])
res = {"GLIF (same cells, same trials)": stats(G)}
for v in ("vivo", "vitro"):
    for cd in sorted(glob.glob(f"{D}/{v}/*/")):
        name = os.path.basename(cd.rstrip("/"))
        fs = [[f"{cd}/{'control_a1' if name.startswith('control') else 'ampa_only_a' + name.split('_')[1]}_cell{c}_t{k}.npz" for k in range(K)] for c in cells]
        if not all(os.path.exists(f) for r in fs for f in r):
            continue
        C = np.zeros((len(cells), K)); nb = ns = 0
        for i, r in enumerate(fs):
            for k, f in enumerate(r):
                s = np.load(f)["spikes"]; s = s[(s >= A) & (s < B)]; C[i, k] = len(s)
                if len(s) > 1:
                    isi = np.diff(s); inb = np.zeros(len(s), bool); inb[1:] |= isi < 10; inb[:-1] |= isi < 10
                    nb += inb.sum()
                ns += len(s)
        res[f"{v} {name}"] = stats(C, (nb, ns))
json.dump(res, open(f"{D}/summary.json", "w"), indent=1)
for k, v in res.items():
    print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in v.items() if not a.endswith("per_cell")})
