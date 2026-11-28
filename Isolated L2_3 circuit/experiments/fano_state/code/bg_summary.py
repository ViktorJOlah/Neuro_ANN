"""Summary of the background sweep (bg_sweep.py): rate, tail and probe Vm per setting.
    python code/bg_summary.py /home/user/v1/bg -> results/bg_sweep.json"""
import glob, json, os, sys
import h5py, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from circuit.hybrid import _read_spikes  # noqa: E402
pc = h5py.File("/home/user/v1/H/ids.h5")["pc_to_l23"][()]
out = {}
for d in sorted(glob.glob(os.path.join(sys.argv[1], "bg_*/final"))):
    r = json.load(open(d + "/run.json")); i, t = _read_spikes(d + "/spikes.h5", "l23"); m = (t >= 500) & (t < 3000)
    rate = np.bincount(i[m], minlength=65949)[:65949][pc] / 2.5
    s = np.sort(rate)[::-1]; v = np.load(d + "/probe_v.npy")[500:]
    sub = np.where(v < -45, v, np.nan)
    out[d.split("/")[-2]] = dict(sigma=r["bg_noise"], inh=r.get("bg_inh", 0), gain=r["gain"], mean_rate=float(rate.mean()),
        top10_share=float(s[:len(s) // 10].sum() / s.sum()), p99=float(np.percentile(rate, 99)), max=float(s[0]),
        silent=float((rate == 0).mean()), vm_mean=float(np.nanmean(sub)), vm_sd=float(np.nanmedian(np.nanstd(sub, 0))),
        frac_within5_of_thr=float(np.nanmean(v > -55)))
    print(d.split("/")[-2], {k: round(x, 3) for k, x in out[d.split("/")[-2]].items()})
json.dump(out, open(os.path.join(HERE, "results", "bg_sweep.json"), "w"), indent=1)
