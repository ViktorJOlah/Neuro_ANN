"""Superimposed traces and the PR 11/13 comparison metrics for one cell: recording vs Allen models vs ANN fits.

Run from "Isolated L2_3 circuit/":
    python experiments/standard_pipeline/report.py --cell 521409057

Uses experiments/real_cells/code/compare.py's metric functions unchanged (Γ ±4 ms, Γ / repeat Γ, spike-train EV
ratio, count error, van Rossum, latency, ISI, Vm EV / RMSE away from spikes, clipped RMSE, steady-state error),
scored from 450 ms on every held-out test sweep. Output: results/<cell>/report/ (table.csv, table.md, figures).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(EXP, "real_cells", "code"))
import compare as cmp  # noqa: E402

MODELS = ("standard_pipeline", "standard_timing", "standard", "allactive", "glif1_LIF", "glif3_LIF-ASC")
LABEL = {"standard_pipeline": "ANN, full Standard pipeline (new)", "standard_timing": "ANN, shortcut + timing refit (PR 13)",
         "standard": "ANN, shortcut (PR 11)", "allactive": "Allen all-active NEURON", "glif1_LIF": "Allen GLIF1 (LIF)",
         "glif3_LIF-ASC": "Allen GLIF3 (LIF-ASC)"}
COL = {"standard_pipeline": "#d62728", "standard_timing": "#e7a1c5", "standard": "#f2b56b", "allactive": "#1b9e77",
       "glif1_LIF": "#7570b3", "glif3_LIF-ASC": "#a6a2d6"}
SHOW = ("allactive", "glif1_LIF", "standard_pipeline")       # traces drawn over the recording
ROWS = [("noise", "gamma", "Noise 2: Γ (±4 ms) ↑"), ("noise", "gamma_norm", "Noise 2: Γ / repeat Γ ↑"),
        ("noise", "spike_ev_ratio", "Noise 2: spike-train EV / ceiling ↑"),
        ("noise", "count_abs_err", "Noise 2: |spike-count error| ↓"), ("noise", "count_bias", "Noise 2: count bias"),
        ("noise", "vr_dist", "Noise 2: van Rossum per spike ↓"), ("noise", "vm_ev_sub", "Noise 2: Vm EV away from spikes ↑"),
        ("noise", "rmse_sub_mV", "Noise 2: Vm RMSE away from spikes (mV) ↓"), ("noise", "rmse_clip_mV", "Noise 2: clipped Vm RMSE (mV) ↓"),
        ("noise", "isi_mean_rel_err", "Noise 2: mean-ISI rel. error ↓"), ("noise", "isi_cv_err", "Noise 2: ISI CV error ↓"),
        ("square", "vm_ev_sub", "Square: Vm EV away from spikes ↑"), ("square", "rmse_sub_mV", "Square: Vm RMSE away from spikes (mV) ↓"),
        ("square", "ss_err_mV", "Square: subthreshold steady-state error (mV) ↓"),
        ("square", "count_abs_err", "Square: |spike-count error| ↓"), ("square", "latency_err_ms", "Square: first-spike latency error (ms) ↓"),
        ("square", "gamma", "Square: Γ"), ("ramp", "count_abs_err", "Ramp: |spike-count error| ↓"),
        ("ramp", "rmse_sub_mV", "Ramp: Vm RMSE away from spikes (mV) ↓"), ("ramp", "latency_err_ms", "Ramp: first-spike time error (ms) ↓")]


def first_spike_err(r, d, P):
    td, tm = d["spk"], P["spk"]
    td, tm = td[td >= cmp.SEED], tm[tm >= cmp.SEED]
    return float(abs(tm[0] - td[0])) if len(td) and len(tm) else np.nan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", required=True)
    args = ap.parse_args()
    cmp.MODELS = MODELS
    meta, test, data, preds = cmp.load_cell(args.cell)
    out = os.path.join(HERE, "results", args.cell, "report")
    os.makedirs(out, exist_ok=True)
    intr, nm = cmp.noise_metrics(test, data, preds)
    per = {m: [] for m in preds}
    for m, P in preds.items():
        for r in test:
            x = cmp.sweep_metrics(r, data[r["sweep"]]["V"], data[r["sweep"]]["spk"], P[r["sweep"]]["vm"], P[r["sweep"]]["spk"])
            if r["protocol"] == "ramp":
                x["latency_err_ms"] = first_spike_err(r, data[r["sweep"]], P[r["sweep"]])
            per[m].append(dict(protocol=r["protocol"], sweep=r["sweep"], amp=r["amp_pA"], **x))
    table = {}
    for m in preds:
        for p, k, _ in ROWS:
            rr = [x for x in per[m] if x["protocol"] == p]
            if k == "count_abs_err":
                v = [abs(x["count_err"]) for x in rr]
            elif k == "count_bias":
                v = [x["count_err"] for x in rr]
            elif k == "gamma":
                v = [x["gamma"] for x in rr if x["n_data"] > 0 or x["n_model"] > 0]
            elif k in ("gamma_norm", "spike_ev_ratio"):
                v = [nm.get(m, {}).get(k, np.nan)]
            else:
                v = [x[k] for x in rr if k in x and x[k] is not None and np.isfinite(x[k])]
            table[(m, p, k)] = float(np.nanmean(v)) if len(v) else np.nan
    with open(os.path.join(out, "table.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric"] + [LABEL[m] for m in MODELS if m in preds])
        for p, k, lab in ROWS:
            w.writerow([lab] + [f"{table[(m, p, k)]:.3f}" for m in MODELS if m in preds])
    with open(os.path.join(out, "table.md"), "w") as f:
        ms = [m for m in MODELS if m in preds]
        f.write("| metric | " + " | ".join(LABEL[m] for m in ms) + " |\n|---|" + "---|" * len(ms) + "\n")
        for p, k, lab in ROWS:
            f.write(f"| {lab} | " + " | ".join("–" if not np.isfinite(table[(m, p, k)]) else f"{table[(m, p, k)]:.2f}" for m in ms) + " |\n")
        f.write(f"\nCell's own Noise 2 repeat-to-repeat Γ: {intr.get('gamma_repeat', np.nan):.2f}; "
                f"repeat spike-train EV: {intr.get('spike_ev_repeat', np.nan):.2f}.\n")
    json.dump(dict(intrinsic=intr, table={f"{m}|{p}|{k}": v for (m, p, k), v in table.items()}, per_sweep=per),
              open(os.path.join(out, "metrics.json"), "w"), indent=1, default=float)
    print(open(os.path.join(out, "table.md")).read())
    figures(test, data, preds, out, args.cell, table)


def trace_panel(ax, t, V, preds, sweep, lo, hi, lw=0.9):
    ax.plot(t[lo:hi], V[lo:hi], color="k", lw=1.4, label="recording")
    for m in SHOW:
        if m in preds:
            ax.plot(t[lo:hi], preds[m][sweep]["vm"][lo:hi], color=COL[m], lw=lw, alpha=0.9, label=LABEL[m])
    ax.spines[["top", "right"]].set_visible(False)


def rasters(ax, data, preds, sweep, lo, hi, y0=0):
    rows = [("recording", data[sweep]["spk"], "k")] + [(LABEL[m], preds[m][sweep]["spk"], COL[m]) for m in SHOW if m in preds]
    for j, (lab, s, c) in enumerate(rows):
        s = s[(s >= lo) & (s < hi)] / 1000
        ax.vlines(s, y0 - j - 0.4, y0 - j + 0.4, color=c, lw=1)
    ax.set_yticks([y0 - j for j in range(len(rows))], [r[0].split(",")[0].replace("Allen ", "") for r in rows], fontsize=7)
    ax.spines[["top", "right", "left"]].set_visible(False)


def figures(test, data, preds, out, cell, table):
    sq = sorted([r for r in test if r["stimulus"] == "Long Square"], key=lambda r: r["amp_pA"])
    nz = [r for r in test if r["stimulus"] == "Noise 2"]
    rp = [r for r in test if r["protocol"] == "ramp"]

    # 1. Long Square test sweeps, all superimposed
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), sharex=True)
    for ax, r in zip(axes.ravel(), sq):
        V = data[r["sweep"]]["V"]; t = np.arange(len(V)) / 1000
        trace_panel(ax, t, V, preds, r["sweep"], 300, 1800)
        n = {m: len(preds[m][r["sweep"]]["spk"][preds[m][r["sweep"]]["spk"] >= cmp.SEED]) for m in SHOW if m in preds}
        ax.set_title(f"{r['amp_pA']:.0f} pA (sweep {r['sweep']}): spikes rec {r['n_spikes']} | "
                     + " ".join(f"{k[:4] if not k.startswith('standard') else 'ANN'} {v}" for k, v in n.items()), fontsize=9)
        ax.set_ylabel("Vm (mV)")
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    axes[0, 0].legend(frameon=False, fontsize=7, loc="upper left")
    fig.suptitle(f"Cell {cell}, held-out Long Square steps: recording (black), Allen all-active (green), "
                 "Allen GLIF1 (purple), ANN from the full Standard pipeline (red). 450 ms recorded seed, then free running.", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig1_long_squares.png"), dpi=150); plt.close(fig)

    # 2. Noise 2: whole sweep with rasters + two zooms
    r = nz[0]; V = data[r["sweep"]]["V"]; t = np.arange(len(V)) / 1000
    fig = plt.figure(figsize=(15, 11))
    gs = fig.add_gridspec(4, 2, height_ratios=[2.2, 1.2, 2.2, 2.2])
    a0 = fig.add_subplot(gs[0, :]); trace_panel(a0, t, V, preds, r["sweep"], 450, len(V), lw=0.5)
    a0.set_ylabel("Vm (mV)"); a0.legend(frameon=False, fontsize=7, loc="upper left", ncol=4)
    a0.set_title(f"Noise 2, sweep {r['sweep']} (held out for every model)", fontsize=10)
    a1 = fig.add_subplot(gs[1, :], sharex=a0)
    y = 0
    for rr in nz:   # all recorded repeats, then the models (deterministic: one row each)
        s = data[rr["sweep"]]["spk"]; s = s[s >= 450] / 1000
        a1.vlines(s, y - 0.4, y + 0.4, color="k", lw=0.8); y -= 1
    for m in SHOW:
        if m in preds:
            s = preds[m][r["sweep"]]["spk"]; s = s[s >= 450] / 1000
            a1.vlines(s, y - 0.4, y + 0.4, color=COL[m], lw=0.8); y -= 1
    a1.set_yticks(list(range(0, y, -1)), [f"rec {k+1}" for k in range(len(nz))] +
                  [LABEL[m].split(",")[0].replace("Allen ", "") for m in SHOW if m in preds], fontsize=7)
    a1.set_xlabel("time (s)"); a1.spines[["top", "right", "left"]].set_visible(False)
    spk = data[r["sweep"]]["spk"]
    zooms = [(9000, 11000), (16500, 18500)]
    for j, (lo, hi) in enumerate(zooms):
        for k, (l2, h2) in enumerate(((lo, lo + 1000), (lo + 1000, hi))):
            ax = fig.add_subplot(gs[2 + j, k]); trace_panel(ax, t, V, preds, r["sweep"], l2, h2)
            ax.set_ylabel("Vm (mV)"); ax.set_xlabel("time (s)")
    fig.suptitle(f"Cell {cell}, Noise 2: superimposed Vm, spike rasters (3 recorded repeats vs each model), and 1 s zooms", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig2_noise2.png"), dpi=150); plt.close(fig)

    # 3. Ramp
    r = rp[0]; V = data[r["sweep"]]["V"]; t = np.arange(len(V)) / 1000
    fig, (a, b) = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [2, 1]})
    trace_panel(a, t, V, preds, r["sweep"], 450, len(V), lw=0.6); a.set_ylabel("Vm (mV)"); a.set_xlabel("time (s)")
    a.legend(frameon=False, fontsize=7, loc="upper left")
    f0 = int(spk[0]) if False else int(data[r["sweep"]]["spk"][0])
    trace_panel(b, t, V, preds, r["sweep"], f0 - 1500, min(len(V), f0 + 800)); b.set_xlabel("time (s)")
    fig.suptitle(f"Cell {cell}, held-out ramp (sweep {r['sweep']}); right: around the first recorded spike", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig3_ramp.png"), dpi=150); plt.close(fig)

    # 4. summary bars + f-I
    keys = [("noise", "gamma", "Noise Γ ↑"), ("noise", "gamma_norm", "Γ / repeat ↑"), ("noise", "count_abs_err", "|count err| noise ↓"),
            ("noise", "rmse_sub_mV", "Noise Vm RMSE (mV) ↓"), ("square", "rmse_sub_mV", "Square Vm RMSE (mV) ↓"),
            ("square", "ss_err_mV", "Steady-state err (mV) ↓"), ("square", "latency_err_ms", "Latency err (ms) ↓")]
    ms = [m for m in MODELS if m in preds]
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
    for ax, (p, k, lab) in zip(axes.ravel(), keys):
        v = [table[(m, p, k)] for m in ms]
        ax.bar(range(len(ms)), v, color=[COL[m] for m in ms])
        ax.set_xticks(range(len(ms)), [LABEL[m].replace(", ", "\n").replace("Allen ", "") for m in ms], fontsize=6, rotation=45, ha="right")
        ax.set_title(lab, fontsize=9); ax.spines[["top", "right"]].set_visible(False)
        for i, x in enumerate(v):
            if np.isfinite(x):
                ax.text(i, x, f"{x:.2f}", ha="center", va="bottom", fontsize=7)
    ax = axes.ravel()[-1]
    amps = [r["amp_pA"] for r in sq]
    ax.plot(amps, [r["n_spikes"] for r in sq], "-o", color="k", ms=4, label="recording")
    for m in ms:
        ax.plot(amps, [len(preds[m][r["sweep"]]["spk"][preds[m][r["sweep"]]["spk"] >= cmp.SEED]) for r in sq], "-o", ms=3,
                color=COL[m], label=LABEL[m], lw=1)
    ax.set_xlabel("step (pA)"); ax.set_ylabel("spikes in 1 s"); ax.set_title("f–I, held-out steps", fontsize=9)
    ax.legend(frameon=False, fontsize=6); ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(f"Cell {cell}: held-out test sweeps, metrics as in the PR 11/13 comparison", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig4_metrics.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
