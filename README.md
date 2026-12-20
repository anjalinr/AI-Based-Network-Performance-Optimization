# AI-Based Network Performance Optimization: Classical vs ML

Simulation, experiments, figures and tables for the assignment. All numbers come from `results/` (10 seeds, mean ± 95% t-CI).

## 1. What is simulated
Single 5G gNB, 20 MHz carrier. Decision = share of the carrier given to a service slice: A1..A5 = 20/40/60/80/100 %.

**Objective:** minimise resource used subject to QoS: mean latency ≤ 50 ms, packet loss ≤ 1 %, throughput ≥ 0.99·min(L, 10 Mbps).

**State:** N users, per-user rate r ~ U(0.1, 1) Mbps (offered load L = N·r), SINR ~ U(0, 28) dB.

**Link:** C_a = a · B · η · (1 − 0.0015·N) · min(log2(1+SINR), 7.4), η = 0.75.
**Queue:** M/M/1/K (K = 100 packets of 12 000 bit). Loss = blocking probability, latency = 5 ms + L_sys/λ_eff, throughput = L(1 − P_K).
The queue formulas were checked against an event-driven simulation (`validate_queue.py`): ≤ 0.64 % delay error, loss within ~1 SE.

**Ground truth (oracle):** smallest action whose QoS holds with probability ≥ 0.95 under random burstiness (σ = 0.15) and fading (σ = 2 dB), Monte-Carlo M = 64; otherwise A5 (the state is "infeasible").

**What the controller sees:** noisy measurements (load σ = 10 %, SINR σ = 1.5 dB). Realisations are shared across methods.

## 2. Methods (all tuned methods use the same oracle labels)
| Method | Notes |
|---|---|
| Static A5 / A3 | no adaptation |
| Fixed-threshold rule | load thresholds at 20/40/60/80 % of a nominal 75 Mbps |
| Tuned load-only rule | thresholds fitted by coordinate descent on macro-F1 |
| Capacity-aware rule | smallest a with L̂ ≤ θ·a·Ĉ5, θ tuned on a grid (~0.70) |
| DT / RF / MLP (raw features N, L, SINR, C5) | hyper-parameters chosen on validation macro-F1 |
| DT / RF (normalised: ρ5 = L/C5, C5, N) | tests extrapolation |
| DT load-only | isolates the value of SINR info |
| Oracle | reference |

Protocol: 70/15/15 split, 10 seeds. Two training regimes: N = 10–50 (24 000 samples) and N = 10–100 (36 000). Tests: Low (10–20), Medium (30–50), High (60–100, unseen in the first regime), SINR bands, load sweep, measurement-noise sweep, timing/size.

## 3. Headline results (trained N = 10–50; "extra violation" = QoS-violation rate minus the oracle's, pp)
| Test | Fixed rule | Tuned load rule | Capacity rule | DT | RF | MLP |
|---|---|---|---|---|---|---|
| In range (all) | 27.0 | 19.3 | 1.3 | 1.0 | 0.8 | 0.8 |
| Low | 23.2 | 19.2 | 1.7 | 0.9 | 0.8 | 0.9 |
| Medium | 28.4 | 18.0 | 1.0 | 1.0 | 0.8 | 0.7 |
| High (unseen) | 18.5 | 8.3 | 0.4 | 7.9 | 8.9 | 1.2 |

Resource use in range is ≈ 0.51 for all SINR-aware methods (oracle 0.517); static A5 uses 1.0.

1. **Load-only controllers fail** (19–27 pp extra violation). Most of the gain comes from using SINR/capacity information, not from ML.
2. **ML vs a tuned capacity-aware rule:** a small but statistically significant edge in range (0.3–0.5 pp, paired p < 0.01), mostly at low load and poor SINR (poor-SINR band: ML 1.1–1.6 pp vs rule 3.4 pp). No significant difference in Medium.
3. **Extrapolation:** trees trained on N ≤ 50 degrade on N = 60–100 (DT 7.9, RF 8.9 pp), because trees cannot predict outside the training range. Normalised features fix most of it (DT-norm 1.5, MLP 1.2), and the capacity rule does best (0.4). Training on N = 10–100 removes the problem (all models 0.4–0.9 pp on High).
4. **Noise:** every method degrades about equally (≈ 0.3–1.4 pp at 0.5×–1× noise to ≈ 5.5 pp at 3×); ML is not meaningfully more robust than the capacity rule.
5. **Cost (seed 0):** rules 0.1–0.3 µs; DT 0.7 µs hand-coded (≈ 80 µs through scikit-learn), 405 nodes, 42 kB; MLP ≈ 134 µs, 2 565 params; RF ≈ 4.9 ms single-call, 5.9 MB. Training: DT ~1 s, MLP ~4 s, RF ~9 s. A small DT is the best accuracy-per-cost choice.

## 4. Honest limitations
- The simulator is analytical (M/M/1/K + Shannon-style capacity), not a validated 5G system-level simulator; labels, oracle and scoring share one model.
- The throughput constraint is implied by the loss constraint (T = L(1 − P)); it never binds alone.
- ~49 % of High states are infeasible for any allocation; this is why "extra violation vs oracle" is reported, not raw violation.
- Seeds replicate data generation and model fitting, so p-values are indicative.
- The capacity rule ignores latency, which explains its small deficit at low load.
- Why RF-norm extrapolates worse than DT-norm is untested (hypothesis: absolute N / C5 features).
- Tuned load thresholds are unstable across seeds, e.g. [11.8, 25.5, 32.3, 33.1] Mbps in seed 0.
- Timing is single-thread CPU wall-clock on a cloud container.

## 5. Files
- **`netopt_assignment.ipynb`: the main deliverable.** Walks through Parts 1-4 with explanations, live single-seed run (~30 s) and the 10-seed results. Open with `jupyter notebook` from this folder. `requirements.txt` lists the libraries (tested with Python 3.13, numpy 2.5, pandas 3.0, scipy 1.18, scikit-learn 1.9, matplotlib 3.11).
- `sim.py` model and data generation; `methods.py` baselines/ML; `run_all.py N_SEEDS` experiments; `make_figures.py` figures and tables; `calibrate.py`, `validate_queue.py` sanity checks.
- `results/summary_tables.md` all tables; `results/*.csv` raw results; `figures/fig1..fig8`; `data/` seed-0 datasets (with `label`, `feasible`, `split`).
- Reproduce: `python3 run_all.py 10 && python3 make_figures.py` (~10 min).
