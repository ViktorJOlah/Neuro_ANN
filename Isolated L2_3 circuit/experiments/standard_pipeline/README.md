# Standard pipeline from scratch on a real recording (cell 521409057)

Viktor (2026-12-02): fit the real Allen Cell Types recording of cell 521409057 with *the exact pipeline that produced the
Standard* (all stages, subthreshold → spiking → near-threshold → first ISI), and compare with Allen's own models on
superimposed traces with the PR 11/13 metrics.

Earlier fits of this cell (PR 11, PR 13, the population library) used a **shortcut**: start from the Standard's weights,
rescale by rheobase, 250 Adam steps, Nelder–Mead on 5 spike parameters. Here nothing is carried over from the Standard.

## The six stages (`pipeline.py --cell <id> --stage <name>`)
| stage | original script (cell 487661754) | what is fitted |
|---|---|---|
| `izh` | izhikevich_subthreshold/run.py --variant spiking | Izhikevich alone, spike-free square + noise; I-V least squares (rheobase pinned to the cell's), grid on time_scale/a, 600 Adam steps on V0, Vs, a, time_scale |
| `frontend` | current_window/run.py --model cnnlstm | CNN-LSTM on the 64 ms current window, closed loop, Vm MSE after 200 ms, 600 Adam steps, best validation kept |
| `spike` | spiking/spiking.py | V_th, c, d by Nelder–Mead (250), clipped Vm + van Rossum + 0.1 count |
| `branches` | conductance_branches/spiking_branches.py --fast-k | NaTs+Nap, Ca→SK (SK pinned 1), Kv3.1, BK: 11 parameters, Nelder–Mead 500 × 3 starts |
| `ls` | fit_currents.py --slow | least squares on the inverted Izhikevich input for 7 branch scales + bias + d (−50..−40 mV ×5), then NM on V_th, c, bias |
| `isi` | fit_currents.py --keep-base --isi-loss 1.0 | same NM + first-ISI term on strong steps |
| `export` | (export_standard.py) | Standard-format folder `results/<cell>/model/` (loads with `standard_model.load`), test predictions to `real_cells/results/<cell>/standard_pipeline/` |

`report.py --cell <id>` scores every model with `real_cells/code/compare.py`'s metrics and draws the figures in
`results/<cell>/report/`.

## Adaptations forced by real data
* 1.9 min of training sweeps (19 Long Squares, 3 Noise 1, 2 Ramps). Stages 1–2 use spike-free squares plus each sweep's
  stretch up to 10 ms before its first spike, in ≤ 3 s pieces with the real 63 ms current history; validation = squares
  −50 and 170 pA + one Noise 1 pre-spike stretch.
* Segments for stages 3–6 are drawn with replacement (13 spiking sweeps instead of hundreds of sims).
* First-ISI "strong steps": the original used ≥ 2.15 × rheobase; this cell's largest step is 1.67 ×, so ≥ 1.25 × (270, 310, 350 pA).
* No NEURON block references for a real cell, so SK/Kv/BK block tests are skipped.

## What happened in each stage (cell 521409057)
* `izh`: rheobase pinned at 210 pA; best validation RMSE 0.43 mV.
* `frontend`: the CNN-LSTM never beat the Izhikevich-only fit on validation (0.97–2.2 mV vs 0.43), so the best-validation
  rule kept step 0: **the front end is effectively untrained** (Dense head ~0). With < 1 min of subthreshold training data it overfits.
* `spike`: V_th −42.7, c −41.5, d 20.6. Noise Γ 0.27, over-fires 1.7×.
* `branches`: best start 1 (loss 1.87). Na 0.23×, Kv3.1 0.23×, BK 0.13×, Ca 1.36×.
* `ls`: LS RMS 2.95 → 1.28; d hits its −20 bound, Im 7.3×, K_P 0.83×, SK 0.54×, BK/Ih 0. NM: V_th −40.2, c −46.3.
* `isi`: first ISIs 42/34/29 ms vs recorded 52/37/26 ms.

## Results (held-out test sweeps; `results/521409057/report/table.md`)
| metric | new pipeline | PR 13 timing refit | all-active | GLIF1 | GLIF3 |
|---|---|---|---|---|---|
| Noise 2 Γ ↑ | 0.28 | 0.13 | 0.25 | **0.31** | 0.18 |
| Γ / repeat Γ (0.61) ↑ | 0.46 | 0.21 | 0.40 | **0.50** | 0.29 |
| spike-train EV / ceiling ↑ | **0.63** | 0.38 | 0.57 | 0.57 | 0.27 |
| noise \|count err\| ↓ | 9.3 (+) | **3.3** | 7.3 | 15.7 | 9.7 |
| noise Vm RMSE away from spikes (mV) ↓ | 2.75 | **1.33** | 4.38 | 1.53 | 3.00 |
| square Vm RMSE away from spikes (mV) ↓ | 2.25 | **1.85** | 3.46 | 2.84 | 3.02 |
| square steady-state error (mV) ↓ | 1.74 | **1.01** | 3.82 | 3.04 | 2.13 |
| square first-spike latency err (ms) ↓ | 19.6 | 30.0 | 22.4 | – | **7.8** |
| ramp Vm RMSE away from spikes (mV) ↓ | **2.25** | 2.82 | 3.72 | 5.04 | 2.86 |

No model fires on the held-out ramp (recorded: 11 spikes at the end).

## Synaptic kernel layer (default architecture)
The kernel layer changes only how synaptic input enters; somatic current injection (everything above) is unchanged.
Calibrated from S alone (`kernel_calibration/calibrate.py --model-dir standard_pipeline/results/521409057/model
--tag 521409057_pipeline`): correction k0 1.00, c1 ≈ 0, c2 ≈ 0. Since the front end is untrained, the bypass path already
equals the full path (identity correction, held-out RMSE 0.001 mV).
