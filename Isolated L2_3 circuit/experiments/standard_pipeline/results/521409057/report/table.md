| metric | ANN, full Standard pipeline (new) | ANN, shortcut + timing refit (PR 13) | ANN, shortcut (PR 11) | Allen all-active NEURON | Allen GLIF1 (LIF) | Allen GLIF3 (LIF-ASC) |
|---|---|---|---|---|---|---|
| Noise 2: Γ (±4 ms) ↑ | 0.28 | 0.13 | 0.08 | 0.25 | 0.31 | 0.18 |
| Noise 2: Γ / repeat Γ ↑ | 0.46 | 0.21 | 0.13 | 0.40 | 0.50 | 0.29 |
| Noise 2: spike-train EV / ceiling ↑ | 0.63 | 0.38 | 0.10 | 0.57 | 0.57 | 0.27 |
| Noise 2: |spike-count error| ↓ | 9.33 | 3.33 | 9.67 | 7.33 | 15.67 | 9.67 |
| Noise 2: count bias | 9.33 | 3.33 | -9.67 | 7.33 | -15.67 | -9.67 |
| Noise 2: van Rossum per spike ↓ | 0.11 | 0.11 | 0.11 | 0.11 | 0.10 | 0.11 |
| Noise 2: Vm EV away from spikes ↑ | 0.97 | 0.99 | 0.98 | 0.90 | 0.98 | 0.92 |
| Noise 2: Vm RMSE away from spikes (mV) ↓ | 2.75 | 1.33 | 1.63 | 4.38 | 1.53 | 3.00 |
| Noise 2: clipped Vm RMSE (mV) ↓ | 3.97 | 3.47 | 3.86 | 5.60 | 6.10 | 8.70 |
| Noise 2: mean-ISI rel. error ↓ | 0.15 | 0.06 | 0.22 | 0.12 | 0.64 | 0.22 |
| Noise 2: ISI CV error ↓ | 0.24 | 0.20 | 0.36 | 0.01 | 3.02 | 0.31 |
| Square: Vm EV away from spikes ↑ | 0.97 | 0.98 | 0.97 | 0.73 | 0.93 | 0.82 |
| Square: Vm RMSE away from spikes (mV) ↓ | 2.25 | 1.85 | 2.03 | 3.46 | 2.84 | 3.02 |
| Square: subthreshold steady-state error (mV) ↓ | 1.74 | 1.01 | 1.07 | 3.82 | 3.04 | 2.13 |
| Square: |spike-count error| ↓ | 1.22 | 0.44 | 0.67 | 0.44 | 2.56 | 0.89 |
| Square: first-spike latency error (ms) ↓ | 19.64 | 30.01 | 50.01 | 22.44 | – | 7.84 |
| Square: Γ | 0.08 | -0.04 | -0.03 | 0.03 | 0.00 | 0.09 |
| Ramp: |spike-count error| ↓ | 11.00 | 11.00 | 11.00 | 11.00 | 11.00 | 11.00 |
| Ramp: Vm RMSE away from spikes (mV) ↓ | 2.25 | 2.82 | 2.91 | 3.72 | 5.04 | 2.86 |
| Ramp: first-spike time error (ms) ↓ | – | – | – | – | – | – |

Cell's own Noise 2 repeat-to-repeat Γ: 0.61; repeat spike-train EV: 0.78.
