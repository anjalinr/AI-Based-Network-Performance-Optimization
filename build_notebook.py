import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
def code(s): C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# AI-Based Network Performance Optimization: Classical vs ML Approach
**M.Tech assignment – full solution notebook (simulation, experiments, analysis).**

How to use this notebook
* Run it from the project folder (the one that contains `sim.py`, `methods.py`, `run_all.py`, `results/`, `figures/`).
* Cells in **Part 2** and the first half of **Part 3** run *live* (one fresh random seed, about 1–2 minutes).
* The headline numbers (mean ± 95 % CI over **10 seeds**) are read from `results/*.csv`, produced by `python3 run_all.py 10` (about 10 minutes). Nothing in the notebook is typed in by hand: every table is computed from those files.
* Requirements: Python 3.10+, `numpy pandas scipy scikit-learn matplotlib` (+ `jupyter`).

| Assignment part | Where in this notebook |
|---|---|
| Part 1 – literature review & problem identification | Section 1 |
| Part 2 – implementation / simulation | Section 2 |
| Part 3 – result analysis | Section 3 |
| Part 4 – conclusion & future scope | Section 4 |
| Requirement-by-requirement checklist and honest limitations | Section 5 |
""")

code(r"""
import os, sys, time, json, warnings
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from IPython.display import Image, display, Markdown
warnings.filterwarnings("ignore")
sys.path.insert(0, os.getcwd()); sys.argv = ["notebook", "1"]   # run_all reads argv at import
import sim, methods as M, run_all as RA
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .25})
A = sim.ACTIONS
print("sklearn", __import__("sklearn").__version__, "| numpy", np.__version__, "| pandas", pd.__version__)
""")

# ------------------------------------------------------------------ PART 1
md(r"""
# 1. Part 1 – Literature review and problem identification

## 1.1 Role of AI, ML and DL in network optimisation
* **Classical optimisation / rule-based control** uses fixed formulas or thresholds on a few measured quantities (e.g. "if load > X, give 60 % of the resources"). Simple, fast, transparent, but not adaptive.
* **Machine learning (ML)** learns the mapping *network state → good decision* from data. Shallow models (decision tree, random forest) are cheap and interpretable; they suit **tabular KPIs**.
* **Deep learning (DL)** uses multi-layer networks. It pays off with high-dimensional or sequential inputs (traffic time-series, raw radio measurements) and large datasets, at a higher compute and data cost.
* **Reinforcement learning (RL / deep RL)** learns decisions directly from reward feedback in sequential problems (e.g. network slicing over time).

**Network data involved:** traffic/load (offered rate, number of active users), radio quality (SINR, CQI, RSRP), performance KPIs (latency, throughput, packet loss, buffer occupancy), and configuration (bandwidth, scheduler weights).
**Decisions involved:** resource-block / bandwidth share per slice or user group, scheduling, admission control, congestion control, routing, handover.

## 1.2 Scenario and optimisation objective (this project)
A **single 5G NR cell (one gNB, 20 MHz carrier)** serves N active users. Every decision interval the controller chooses one of five **resource-allocation levels** for the traffic slice: `A1..A5 = 20, 40, 60, 80, 100 %` of the carrier.

**Objective:** *minimise the allocated resource* subject to QoS:
* mean latency ≤ 50 ms, packet loss ≤ 1 %, throughput ≥ 0.99·min(offered load, 10 Mbps),
* satisfied with probability ≥ 95 % under traffic burstiness and fading (chance constraint).

## 1.3 Literature review (five works) and verification status
| # | Work | What it contributes | How I verified it |
|---|---|---|---|
| 1 | Bartsiokas, Gkonis, Kaklamani, Venieris (2022), *ML-Based Radio Resource Management in 5G and Beyond Networks: A Survey*, IEEE Access 10, 83507–83528 | Survey of ML for radio resource management | abstract / metadata only |
| 2 | Imtiaz, Koudouridis, Ghauch, Gross (2018), *Random forests for resource allocation in 5G cloud radio access networks based on position information*, EURASIP J. Wireless Commun. Netw. 2018:142 | Random forest for resource allocation | full text |
| 3 | Koo, Mendiratta, Rahman, Walid (2019), *Deep Reinforcement Learning for Network Slicing with Heterogeneous Resource Requirements and Time Varying Traffic Dynamics*, CNSM 2019 (arXiv 1908.03242) | Deep RL for slicing | full text |
| 4 | Havolli & Fetaji (2025), *Performance Evaluation of ML and DL Models for 5G Resource Allocation*, J. Comput. Sci. Inst. 37, 371–378 | Compares ML/DL models; reports accuracy-type results | full text (note: its text says 99.50 % but its own table says 99.10 % for the hybrid model) |
| 5 | Kamel, Najm, Hamoud (2024), *Congestion Control Prediction Model for 5G Environment Based on Supervised and Unsupervised Machine Learning Approach*, IEEE Access | Congestion prediction | abstract only – **check volume/pages on IEEE Xplore before citing** |

Backups (not used in the table): Calabrese et al. (arXiv 1611.10253); Nokane et al. (CSIR review).

## 1.4 Identified gap
Much of the literature reports **prediction accuracy** or compares ML models only with other ML models. I found it **rarely** comparing lightweight tree models against a *tuned classical threshold rule* on **measured network outcomes** (latency, throughput, loss, resource use) across load levels, **including behaviour outside the training load range and inference cost**. (Wording is deliberately "rarely", not "never": I did not survey the whole field.)

## 1.5 Measurable problem statement
> For a single 5G cell with 10–100 active users and cell SINR 0–28 dB, choose the smallest of five resource levels that keeps mean latency ≤ 50 ms, loss ≤ 1 % and throughput on target with ≥ 95 % probability. Compare (i) threshold rules, (ii) a capacity-aware rule and (iii) DT / RF / MLP models, on **resource usage, QoS satisfaction, latency, throughput, loss, decision accuracy, generalisation to unseen load, inference time and model size**.

| Item | Definition |
|---|---|
| **Input features** | measured number of users N, measured load L̂ (Mbps), measured SINR (dB), derived full-carrier capacity Ĉ5 (Mbps), ρ5 = L̂/Ĉ5 |
| **Target / decision** | action A1..A5 (20–100 % of the carrier); training label = chance-constrained oracle action |
| **Network metrics** | resource used, QoS satisfaction %, extra violation vs oracle (pp), latency (ms), throughput (Mbps), loss (%) |
| **Model metrics** | accuracy, macro-F1, under-/over-allocation rate, confusion matrix |
| **Systems metrics** | inference time per decision, model size / parameters, training time |
""")

# ------------------------------------------------------------------ PART 2
md(r"""
# 2. Part 2 – Implementation / simulation

## 2.1 Tool, data source and justification (please read – this is the weakest point and must be stated honestly)
* **Tool:** Python (NumPy, pandas, scikit-learn, Matplotlib) in Jupyter. Chosen because the task needs a *controlled, repeatable* experiment with thousands of labelled operating points, a ground-truth best action, and ML models in the same environment.
* **Data source: synthetic, generated by `sim.py` – no public dataset was used.** The assignment text says *"dataset **or simulator**"*, so a simulator is permitted, but it must be justified and documented. Justification: public 5G traces typically lack (a) the *best* resource action, (b) the counterfactual outcome of the actions *not* taken, and (c) controllable load including unseen load levels. This study needs all three.
* **What this means for validity:** the simulator is an **analytical approximation** (queueing + Shannon-style link model), **not** a validated 5G system-level simulator. Labels, training data and scoring all come from the same model, so results show *how methods behave in a controlled model*, not how a real network behaves. The queue formulas were checked against an event-driven simulation (2.3), which shows the **maths is implemented correctly**, not that the model is realistic.

## 2.2 Model equations (all in `sim.py`)
* Spectral efficiency: SE = min(log₂(1+SINR), 7.4) bit/s/Hz
* Capacity for share *a*: C_a = a · B · η · (1 − 0.0015·N) · SE, with B = 20 MHz, η = 0.75
* Queue: M/M/1/K, K = 100 packets of 12 000 bit; ρ = λ/μ, λ = L/12000, μ = C_a/12000
* Loss = blocking probability P_K; throughput T = L(1 − P_K); latency = 5 ms + mean sojourn time
""")

code(r"""
pd.DataFrame({"parameter": list(sim.PARAMS.keys()), "value": list(sim.PARAMS.values())})
""")

code(r"""
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
s = np.linspace(0, 28, 200)
ax[0].plot(s, sim.spectral_eff(s)); ax[0].set(title="Spectral efficiency (capped at 7.4)", xlabel="SINR (dB)", ylabel="bit/s/Hz")
for a in A: ax[1].plot(s, sim.capacity(a, 30, s)/1e6, label=f"{int(a*100)}%")
ax[1].set(title="Capacity for N=30 users", xlabel="SINR (dB)", ylabel="Mbps"); ax[1].legend(title="share")
L = np.linspace(2, 60, 300)*1e6
lat, loss, thr, ok, _, _ = sim.perf(0.6, 30, L, 15.0)
ax[2].plot(L/1e6, lat, label="latency (ms)"); ax[2].plot(L/1e6, loss*100*10, label="loss % x10")
ax[2].axhline(50, color="k", ls="--", lw=.8); ax[2].set(title="60 % share, N=30, 15 dB", xlabel="offered load (Mbps)", ylim=(0, 120)); ax[2].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
**Reading the plots.** Capacity grows with SINR and with the share *a*. Latency/loss stay flat until the offered load approaches the capacity, then rise sharply – that knee is what the controller must stay away from, while using as few resources as possible.

## 2.3 Check that the queue implementation is correct
`validate_queue.py` simulates the M/M/1/K queue event by event (6 seeds per ρ) and compares with the formulas.
""")

code(r"""
qv = pd.read_csv("results/queue_validation.csv")
display(qv.round(5))
print("max |delay error| = %.2f %%" % qv.delay_rel_err_pct.abs().max())
""")

md(r"""
## 2.4 Ground truth: the chance-constrained oracle
For a *true* state we draw M = 64 random realisations (traffic burstiness σ = 0.15, fading σ = 2 dB), evaluate all five actions, and let the **label** be the **smallest action whose QoS success probability is ≥ 95 %** (A5 if none is – such a state is called *infeasible*). A worked example:
""")

code(r"""
rng = np.random.default_rng(7)
state = dict(N=np.array([40]), L=np.array([22e6]), sinr=np.array([9.0]))
o = sim.oracle_labels(state, rng, M=2000)
ex = pd.DataFrame({"share": [f"{int(a*100)}%" for a in A], "P(QoS ok)": o["p_ok"][0].round(3),
                   "P(latency ok)": o["p_lat"][0].round(3), "P(loss ok)": o["p_loss"][0].round(3)})
display(ex)
print("N=40 users, load 22 Mbps, SINR 9 dB  ->  oracle action: A%d (%d%%)  feasible=%s" % (o["label"][0]+1, A[o["label"][0]]*100, bool(o["feasible"][0])))
""")

md(r"""
## 2.5 Data generation, preprocessing and split
* True states: N ∈ [10, 50] (regime 1; regime 2 uses [10, 100]), per-user rate ~ U(0.1, 1) Mbps (L = N·r), cell SINR ~ U(0, 28) dB.
* **The controller never sees the truth**: it sees noisy measurements (load: 10 % log-normal noise, SINR: 1.5 dB noise).
* Features: raw (N, L̂, SINR, Ĉ5), normalised (ρ5, Ĉ5, N), load-only (L̂). MLP inputs are standardised; trees need no scaling.
* Split **70 / 15 / 15** train / validation / test (random permutation). Validation is used only to choose hyper-parameters (macro-F1; the simpler model wins ties).
""")

code(r"""
SEED = 0
rng = np.random.default_rng(5000 + SEED)
n_tot = 24000
st  = sim.generate_states(n_tot, 10, 50, rng)
orc = sim.oracle_labels(st, rng)
obs = sim.observe(st, rng)
perm = rng.permutation(n_tot)
n_tr, n_va = int(.70*n_tot), int(.15*n_tot)
i_tr, i_va, i_te = perm[:n_tr], perm[n_tr:n_tr+n_va], perm[n_tr+n_va:]
take = lambda d, ix: {k: v[ix] for k, v in d.items()}
obs_tr, obs_va = take(obs, i_tr), take(obs, i_va)
y_tr, y_va = orc["label"][i_tr], orc["label"][i_va]
df = pd.DataFrame({**{"true_"+k: v for k, v in st.items()}, **obs, "label": orc["label"]+1, "feasible": orc["feasible"]})
display(df.head())
print("train/val/test sizes:", len(i_tr), len(i_va), len(i_te), "| infeasible states: %.1f %%" % (100*(1-orc["feasible"].mean())))
lab = pd.Series(orc["label"]+1).value_counts(normalize=True).sort_index()*100
ax = lab.plot.bar(figsize=(5, 3), color="#257de0"); ax.set(title="Oracle label distribution (training range)", ylabel="%", xlabel="action A1..A5"); plt.show()
""")

md(r"""
## 2.6 Methods compared
**Classical / rule-based**
1. *Static A5* (always 100 %) and *Static A3* (always 60 %).
2. *Fixed-threshold rule*: thresholds on **load only** at 20/40/60/80 % of a nominal full-carrier capacity (a typical hand-written rule).
3. *Tuned load-only rule*: same structure, thresholds tuned on the training labels – the **best possible** load-only rule.
4. *Capacity-aware rule*: smallest *a* with L̂ ≤ θ·a·Ĉ5, θ tuned on the training labels. **Uses SINR and N through Ĉ5 – this is the strong classical baseline.**

**ML models** (all trained on exactly the same oracle labels as the tuned rules, for a fair comparison)
Decision tree (raw / normalised / load-only features), random forest (raw / normalised), small MLP (raw features). Hyper-parameter grids: DT depth × min-leaf (8 × 4), RF depth × min-leaf with 100 trees (3 × 3), MLP hidden layers × L2 (2 × 2).
""")

code(r"""
t0 = time.time()
models = M.build_methods(SEED)
for m in models: m.fit(obs_tr, y_tr, obs_va, y_va)
print("trained all methods in %.0f s" % (time.time()-t0))
hp = []
for m in models:
    if isinstance(m, M.SkClassifier): hp.append((m.name, str(m.best_params), round(m.val_f1, 3), round(m.fit_seconds, 1)))
    elif m.tuned: hp.append((m.name, ("theta=%.2f" % m.theta) if isinstance(m, M.RuleCapacity) else str(np.round(m.thr, 1).tolist()), None, None))
pd.DataFrame(hp, columns=["method", "selected hyper-parameters", "validation macro-F1", "fit seconds"])
""")

md(r"""
## 2.7 Test conditions (more than the required two)
Low (10–20 users), Medium (30–50), **High (60–100 users, never seen in training)**, three link-quality bands (poor / medium / good SINR), a load sweep N = 10…100, and a measurement-noise sweep (0.5×–3×).

For every test sample **one random realisation (burstiness + fading) is drawn and shared by all methods**, so methods are compared on identical conditions, and the network metrics (latency, loss, throughput, QoS) are computed by evaluating the chosen action in that realisation.
""")

# ------------------------------------------------------------------ PART 3
md(r"""
# 3. Part 3 – Result analysis

## 3.1 Live single-seed check (this notebook's seed)
""")

code(r"""
ts_split = RA.make_testset({k: v[i_te] for k, v in st.items()}, rng, label=orc["label"][i_te], feasible=orc["feasible"][i_te],
                           obs={k: v[i_te] for k, v in obs.items()})
t_high = RA.make_testset(sim.generate_states(6000, 60, 100, rng), rng)
N_te = ts_split["state"]["N"]
rows = []
for tname, ts, mask in [("In-range (all)", ts_split, None), ("Low 10-20", ts_split, N_te <= 20),
                        ("Medium 30-50", ts_split, (N_te >= 30) & (N_te <= 50)), ("High 60-100 (unseen)", t_high, None)]:
    for m in models + ["ORACLE"]:
        idx = ts["label"].copy() if m == "ORACLE" else m.predict(ts["obs"])
        name = "Oracle" if m == "ORACLE" else m.name
        r = RA.metrics(ts, idx, mask); rows.append(dict(test=tname, method=name, **r))
live = pd.DataFrame(rows)
orc_v = live[live.method == "Oracle"].set_index("test")["viol"]
live["extra_viol_pp"] = (live["viol"] - live["test"].map(orc_v)) * 100
cols = ["method", "resource", "qos_sat", "extra_viol_pp", "lat_mean", "thr_mbps", "loss_pct", "acc", "macro_f1"]
for t in live.test.unique():
    print("\n==", t); display(live[live.test == t][cols].round(3).reset_index(drop=True))
""")

md(r"""
*(One seed is a sample, not a conclusion. The statistically meaningful comparison is the 10-seed analysis below.)*

## 3.2 Main results over 10 seeds (mean ± 95 % CI)
Definitions: **Resource** = mean allocated fraction of the carrier; **QoS sat.** = share of samples meeting latency, loss and throughput targets; **Extra viol.** = QoS-violation rate minus the oracle's (percentage points) – needed because ~15 % of in-range and ~49 % of High states are infeasible for *any* allocation, so even the oracle violates there.
""")

code(r"""
raw = pd.read_csv("results/raw_main.csv")
NS = raw.seed.nunique()
def ci(x):
    x = np.asarray(x, float); return stats.t.ppf(.975, len(x)-1) * x.std(ddof=1) / np.sqrt(len(x))
orc_viol = raw[raw.method == "Oracle (reference)"].set_index(["seed", "regime", "testset"])["viol"]
raw["extra_pp"] = (raw["viol"] - raw.set_index(["seed", "regime", "testset"]).index.map(orc_viol)) * 100
def table(regime, testset, cols=("resource", "qos_sat", "extra_pp", "lat_mean", "thr_mbps", "loss_pct", "acc", "macro_f1")):
    d = raw[(raw.regime == regime) & (raw.testset == testset)]
    out = {}
    for m, g in d.groupby("method", sort=False):
        out[m] = {c: "%.3f ± %.3f" % (g[c].mean(), ci(g[c])) for c in cols}
    return pd.DataFrame(out).T
print("seeds:", NS)
for ts in ["All (own test split)", "Low (10-20 users)", "Medium (30-50 users)", "High (60-100 users) - unseen"]:
    print("\n=== trained N=10-50 | test:", ts); display(table("trained N=10-50", ts))
""")

md(r"""
**What the tables say** (numbers are from the 10-seed run; re-check them in the output above):
* **Load-only controllers fail**: fixed rule 27.0 pp, tuned load rule 19.3 pp, DT on load only 19.7 pp extra violation in range. They cannot see that the same load needs more resource at poor SINR.
* **SINR/capacity-aware methods are close to the oracle**: capacity-aware rule 1.3 pp, DT 1.0, RF 0.8, MLP 0.8, all using ≈ 0.51 of the carrier (oracle 0.517). Static A5 has no violations beyond the oracle's but uses **100 %** of the carrier.
* **Most of the improvement comes from using link-quality information, not from ML itself.** ML adds a small edge over the tuned capacity-aware rule (next cell).
""")

code(r"""
def paired(regime, testset, a="Rule: capacity-aware", bs=("DT (raw features)", "RF (raw features)", "MLP (raw features)", "DT (normalised)", "RF (normalised)")):
    d = raw[(raw.regime == regime) & (raw.testset == testset)].pivot(index="seed", columns="method", values="extra_pp")
    rows = []
    for b in bs:
        diff = d[a] - d[b]; t, p = stats.ttest_rel(d[a], d[b])
        rows.append(dict(model=b, mean_diff_pp=diff.mean(), ci95=ci(diff), p_value=p))
    return pd.DataFrame(rows).round(4)
for ts in ["All (own test split)", "Low (10-20 users)", "Medium (30-50 users)", "High (60-100 users) - unseen"]:
    print("Capacity rule minus model (extra violation, pp; positive = model better) |", ts); display(paired("trained N=10-50", ts))
""")

md(r"""
**Interpretation.** In range, ML beats the tuned capacity-aware rule by only ≈ 0.3–0.5 pp (statistically significant but small), mostly at **low load** (where, in the label analysis, the latency constraint binds more often and the capacity rule does not model latency – a likely explanation, not tested separately) and at **poor SINR**. At medium load there is **no significant difference**. On the unseen High range the capacity rule is *better* than the raw-feature trees (next section). *Caveat:* seeds replicate data generation and model fitting from one simulator, so p-values are indicative only.

## 3.3 Effect of load and generalisation
""")

code(r"""display(Image("figures/fig1_load_sweep.png")); display(Image("figures/fig2_generalisation.png"))""")

md(r"""
* **Load sweep (fig 1):** QoS satisfaction falls with N for *every* method, even the oracle, because a growing share of states is infeasible. The load-only rules are already well below the oracle at N = 10 (≈ 83 % vs ≈ 98 % QoS satisfaction) and stay below at every N. DT and RF (raw features) track the oracle up to N ≈ 50 and then diverge: panel (f) shows them under-allocating (choosing less than the oracle) in the grey region outside the training range, while the capacity rule and the MLP keep tracking it.
* **Generalisation (fig 2):** models trained on 10–50 users are tested on **unseen 60–100 users**. Raw-feature trees degrade sharply (DT 7.9 pp, RF 8.9 pp extra violation) – a tree can only output decisions seen in training and cannot extrapolate along load/user count. **Normalised features (ρ5 = L̂/Ĉ5) fix most of it** (DT-norm 1.5 pp, MLP 1.2 pp), and the capacity-aware rule is best (0.4 pp) because its formula extrapolates by construction. RF-norm is worse than DT-norm (3.6 pp); *why* is untested (hypothesis only: the absolute N / Ĉ5 inputs).
* **Training over the full range (10–100) removes the problem**: every SINR-aware method then sits within ≈ 0.4–0.9 pp of the oracle on High, so the earlier failure was extrapolation, not intrinsic difficulty.
""")

code(r"""
print("=== trained N=10-100 | High (60-100 users)"); display(table("trained N=10-100", "High (60-100 users)"))
""")

md(r"""
## 3.4 Trade-off between resource and QoS, and link-quality bands
""")
code(r"""display(Image("figures/fig3_tradeoff_scenarios.png")); display(Image("figures/fig4_confusion.png"))""")

code(r"""
b = pd.read_csv("results/raw_bands.csv")
ob = b[b.method == "Oracle (reference)"].set_index(["seed", "regime", "band"])["viol"]
b["extra_pp"] = (b["viol"] - b.set_index(["seed", "regime", "band"]).index.map(ob)) * 100
bb = b[b.regime == "trained N=10-50"].groupby(["band", "method"], sort=False).extra_pp.agg(["mean", ci]).round(2)
bb.columns = ["extra_viol_pp", "ci95"]
display(bb.unstack(0)["extra_viol_pp"][["Poor SINR 0-8 dB", "Medium SINR 8-18 dB", "Good SINR 18-28 dB"]])
""")

md(r"""
At **poor SINR** the SINR-aware models are more accurate than the capacity rule (ML ≈ 1.1–1.6 pp vs 3.4 pp); at medium/good SINR all SINR-aware methods are equivalent. Load-only rules fail badly at poor SINR (> 50 pp).

## 3.5 Reliability under noisier measurements
""")
code(r"""
display(Image("figures/fig5_noise_robustness.png"))
nz = pd.read_csv("results/raw_noise.csv"); nz = nz[nz.regime == "trained N=10-50"].copy()
ov = raw[(raw.method == "Oracle (reference)") & (raw.testset == "All (own test split)") & (raw.regime == "trained N=10-50")].set_index("seed")["viol"]
nz["extra_pp"] = (nz["viol"] - nz["seed"].map(ov)) * 100
display(nz.groupby(["method", "noise_mult"]).extra_pp.mean().unstack().round(2).rename_axis("extra QoS violation vs oracle (pp)"))
""")
md(r"""
All SINR-aware methods degrade at about the same rate (see table: capacity rule, DT, RF and MLP are all within ≈ 0.3 pp of each other at 3× noise): **ML is not more robust than the capacity-aware rule**, because the limiting factor is the information lost in the noisy measurements, not the model.

## 3.6 Inference time, complexity and operational overhead
""")
code(r"""
ts_ = pd.read_csv("results/table_timing_size.csv")
display(ts_[["method", "infer_single_us_pure_python", "infer_single_us_sklearn", "infer_batch_us_per_sample", "fit_seconds", "pickle_kB", "depth", "nodes", "n_trees", "nn_params"]].round(2))
display(Image("figures/fig6_quality_vs_cost.png"))
""")
md(r"""
*(Timing is seed 0, single-thread CPU, in a cloud container – only relative magnitudes matter.)*
* **Rules:** ≈ 0.1–0.3 µs, no model to store or retrain.
* **Decision tree:** ≈ 0.7 µs when hand-coded as nested if/else (what an edge controller would run); ≈ 80 µs through scikit-learn's `predict` (mostly library overhead). 405 nodes / 42 kB.
* **MLP:** ≈ 134 µs, 2 565 parameters, 68 kB.
* **Random forest:** ≈ 4.9 ms per single call, 5.9 MB (57 520 nodes) – fine for batches (≈ 11 µs/sample) but heavy for per-user real-time decisions.
* **Operational overhead of applying ML (beyond the numbers):** a data-collection pipeline for load/SINR, periodic retraining when traffic changes (the extrapolation result shows models go stale outside the trained range), monitoring, and a safe fallback (e.g. the capacity rule) if inputs look out of range.
""")
code(r"""display(Image("figures/fig7_decision_maps.png")); display(Image("figures/fig8_small_tree.png"))""")
md(r"""
*Fig 7* shows what each controller does across (SINR, load); *fig 8* shows an illustrative depth-3 tree: it splits on load and on Ĉ5 – i.e. it **re-discovers the capacity idea**, which is also why a hand-written capacity rule is so competitive.

## 3.7 Trade-offs between optimisation quality, reliability and computational cost
| | Quality (extra violation / resource) | Reliability (unseen load, noise) | Compute / memory |
|---|---|---|---|
| Load-only rules | poor (19–27 pp) | poor | negligible |
| Capacity-aware rule | very good (≈1.3 pp in range) | **best on unseen load (0.4 pp)**, equal under noise | negligible |
| Decision tree | very good (≈1.0 pp) | fails to extrapolate unless normalised features are used | tiny if hand-coded |
| Random forest | very good (≈0.8 pp) | same extrapolation weakness | heavy (MBs, ms per call) |
| MLP | very good (≈0.8 pp) | handles extrapolation better (1.2 pp) | small (68 kB), ≈134 µs per call vs ≈0.7 µs for a hand-coded tree |

**Take-away:** the measurable benefit of ML here is *small* once a good classical rule that uses the same information exists. ML's value is that it learns that rule's structure from data without hand-derived formulas, and it can squeeze out a few extra tenths of a point at low load and poor SINR – at the cost of retraining, monitoring and extrapolation risk.
""")

# ------------------------------------------------------------------ PART 4
md(r"""
# 4. Part 4 – Conclusion and future scope

## 4.1 Measured benefits and limitations
**Benefits (measured):** (1) SINR-aware allocation – by rule or ML – meets QoS within ≈ 1 pp of the oracle at ≈ half the carrier, versus load-only rules that are 19–27 pp worse; (2) ML (DT/RF/MLP) improves slightly on a tuned capacity-aware rule in range (≈ 0.3–0.5 pp, significant at low load and poor SINR); (3) a depth-8 decision tree has sub-microsecond hand-coded inference and 42 kB size.
**Limitations (measured):** (1) no significant ML advantage at medium load; (2) trees fail on load beyond the training range (7.9–8.9 pp) unless features are normalised or training covers the range; (3) no robustness advantage under noisy measurements; (4) random forest cost (ms, MBs) is hard to justify for the same accuracy.
**Study limitations (not measured, but important):** the data are synthetic and from an analytical model; labels, training and scoring share that model; the throughput constraint is implied by the loss constraint; ≈ 49 % of High states are infeasible for any allocation; seeds replicate one simulator.

## 4.2 Future scope
* **Online / continual learning** with drift detection, so models follow changing traffic instead of going stale.
* **Multi-objective optimisation** (resource, latency, energy, fairness) with explicit Pareto fronts instead of one constrained objective.
* **Deployment on an edge / near-RT RIC**: export the tree as if/else code, measure real controller latency, add a rule-based safety fallback.
* **Validation on realistic data**: replace the analytical model by a system-level simulator (e.g. ns-3 5G / OMNeT++) and/or measured traces, then re-test whether the small ML edge survives.
* **Sequential decisions** (reinforcement learning) and multi-cell / multi-slice settings.
""")

# ------------------------------------------------------------------ SECTION 5
md(r"""
# 5. Requirement checklist (assignment text → where it is answered)
| Requirement | Answered in |
|---|---|
| P1: role of AI/ML/DL, network data and decisions | 1.1 |
| P1: define scenario and objective | 1.2 |
| P1: review ≥ 5 works, identify gap | 1.3, 1.4 (two papers read at abstract level only; Kamel et al. bibliographic details to be checked) |
| P1: measurable problem statement, features, targets, metrics | 1.5 |
| P2: tool + dataset/simulator, justification, source documented | 2.1–2.3 (synthetic; limits stated) |
| P2: baseline/rule-based solution and ML model | 2.6 |
| P2: preprocessing, train/val/test split, model and hyper-parameters | 2.5, 2.6 |
| P2: ≥ 2 network conditions | 2.7, 3.2–3.4 |
| P3: compare baseline vs AI on network and model metrics | 3.1–3.2 |
| P3: effect of load, generalisation | 3.3 |
| P3: inference time, complexity, operational overhead | 3.6 |
| P3: trade-offs | 3.7 |
| P4: benefits/limitations, future work | 4.1, 4.2 |

## Honest limitations to repeat in the report
1. Synthetic data from an analytical model, not a validated 5G simulator and not measured traces.
2. The oracle label is defined by the same model that scores the methods.
3. The ML task is imitation of that oracle, not a direct optimisation on a real network.
4. The ML advantage over the tuned capacity-aware rule is small; the main gain is from using SINR/capacity information.
5. The cause of RF-norm's weaker extrapolation is a hypothesis (untested).
6. Tuned load thresholds are unstable across seeds (e.g. seed 0: [11.8, 25.5, 32.3, 33.1] Mbps).
7. Timing was measured on one cloud CPU, single thread.
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
nbf.write(nb, "netopt_assignment.ipynb")
print("written", len(C), "cells")
