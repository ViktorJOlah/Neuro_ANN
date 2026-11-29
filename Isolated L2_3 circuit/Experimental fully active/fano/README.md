# Does dendritic NMDA explain the missing Fano and the long tail?

Test of the "dendritic events" candidate from `experiments/fano_state` (the AMPA-only point circuit has Fano 0.7 and
top-10% share 0.29, while in vivo L2/3 has 2.3-2.7 and 0.50). Both versions of the Experimental fully active cell
(`../In vivo constrained`, Smith 2013-fitted dendrites; `../In vitro constrained`) get the full Billeh input of 24
random central-column L2/3 E cells (`cells.json`) on the same 10 trials of the GLIF V1 network that is driven by
the measured LGN state + private variability (`private_756029989`). Synapse placement is fixed per cell across
trials. Two conditions:

* **NMDA on**: the model as fitted.
* **AMPA only**: NMDA blocked and AMPA scaled up (x4.1 / x4.3) until the mean count on trial 0 matches.

The excitatory scale was lowered (x0.925 / x0.9335 of the calibration) so the NMDA-on mean over 0-3 s matches
the GLIF mean of these cells (1.57 Hz). A first set at the calibrated scale (about 4 Hz) gave the same picture.

| 1-3 s counts | mean rate (Hz) | median Fano | top-10% share | CV of rates | max (Hz) | spikes in bursts (ISI < 10 ms) |
|---|---|---|---|---|---|---|
| GLIF, same cells and trials | 1.9 | 1.0 | 0.26 | 0.91 | 6.9 | |
| in vivo version, AMPA only | 1.9 | 1.55 | 0.29 | 1.0 | 7.5 | 1% |
| **in vivo version, NMDA on** | 2.6 | **2.67** | **0.64** | 2.1 | 24 | 12% |
| in vitro version, AMPA only | 1.8 | 1.56 | 0.27 | 0.97 | 6.1 | 3% |
| **in vitro version, NMDA on** | 2.3 | **3.70** | **0.40** | 1.27 | 11.6 | 61% |
| in vivo L2/3 (Neuropixels) | ~1.5 | 2.26 still / 2.69 all | 0.50 | | 23 | |

At the calibrated scale (~4 Hz): in vivo version NMDA on Fano 4.7, top-10% 0.51, CV 1.6; AMPA only 1.6, 0.28,
0.91. In vitro version NMDA on 3.8, 0.35, 1.12; AMPA only 1.5, 0.23, 0.80.

![](fig_active_fano.png)

Reading:
* With NMDA the same inputs give in vivo-like count variability (in vivo version 2.7, in vivo 2.3-2.7) and a long
  tail; blocking NMDA and matching the rate with AMPA puts both back at GLIF/point-model level. Fano of the AMPA-only
  cell (~1.5) barely depends on rate (1.6 at 4 Hz), so the imperfect rate match (NMDA-on 20-35% higher over 1-3 s)
  does not explain the gap.
* The in vivo version's tail is carried by 2 of 24 cells that go into an NMDA-driven high-rate mode (24 and 16 Hz);
  the others fire slightly less than with AMPA only. With 24 cells this is fragile; the CV and the Fano are the more
  robust numbers. The in vitro version bursts much more (61% of spikes) and has a weaker tail.
* Fano increases with rate across cells with NMDA (Spearman +0.37 / +0.15 here, +0.75 at 4 Hz; in vivo +0.25),
  while the point model's falls (-0.74).

Rerun: `python fano/build_trial_inputs.py ...` (header), `python fano/run_all.py --out DIR --jobs 3
[--target-rate 1.57]`, `python fano/analyze.py DIR`, `python fano/plot.py`. ~37 s per cell-trial; ~4 h per version on 3 cores.
