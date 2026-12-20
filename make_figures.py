"""Build all figures and summary tables from results/*.csv (run after run_all.py)."""
import ast, json, os, sys
import numpy as np
import pandas as pd
import matplotlib
INLINE = bool(os.environ.get("NETOPT_INLINE"))
if not INLINE:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from scipy import stats
from sklearn.tree import DecisionTreeClassifier, plot_tree

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
sys.path.insert(0, HERE)
import sim, methods as M

R, F = os.path.join(HERE, "results") + os.sep, os.path.join(HERE, "figures") + os.sep
def _done(fig):
    if INLINE:
        plt.show()
    plt.close(fig)


INK, INK2, GRID, SURF = "#191919", "#666666", "#e8e8e8", "#ffffff"
R1, R2 = "trained N=10-50", "trained N=10-100"
COL = {"DT (raw features)": "#257de0", "Rule: fixed thresholds": "#f47230", "RF (raw features)": "#00b894",
       "Rule: tuned thresholds": "#f2a600", "Rule: capacity-aware": "#ee7fac", "MLP (raw features)": "#008a17",
       "DT (normalised)": "#6a4ce2"}
MRK = {"DT (raw features)": "o", "Rule: fixed thresholds": "s", "RF (raw features)": "^",
       "Rule: tuned thresholds": "D", "Rule: capacity-aware": "v", "MLP (raw features)": "P", "DT (normalised)": "X"}
NEUTRAL = {"Static A5 (100%)": "#8a8a8a", "Static A3 (60%)": "#b0b0b0", "DT (load-only)": "#5c5c5c",
           "RF (normalised)": "#7a7a7a", "Oracle (reference)": INK}
NMRK = {"Static A5 (100%)": "h", "Static A3 (60%)": "p", "DT (load-only)": "<", "RF (normalised)": ">", "Oracle (reference)": "*"}
SHORT = {"DT (raw features)": "DT", "Rule: fixed thresholds": "Fixed rule", "RF (raw features)": "RF",
         "Rule: tuned thresholds": "Tuned load rule", "Rule: capacity-aware": "Capacity rule", "MLP (raw features)": "MLP",
         "DT (normalised)": "DT-norm", "Static A5 (100%)": "Static A5", "Static A3 (60%)": "Static A3",
         "DT (load-only)": "DT load-only", "RF (normalised)": "RF-norm", "Oracle (reference)": "Oracle"}
MAIN7 = list(COL)

plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#bdbdbd", "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "text.color": INK, "axes.facecolor": SURF, "figure.facecolor": SURF,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False})


def style(m):
    if m in COL:
        return dict(color=COL[m], marker=MRK[m], ls="-")
    if m == "Oracle (reference)":
        return dict(color=INK, marker=NMRK[m], ls="--")
    return dict(color=NEUTRAL[m], marker=NMRK[m], ls=":")


def agg(df, keys, cols):
    g = df.groupby(keys)[cols]
    mean, sd, n = g.mean(), g.std(ddof=1), g.count()
    ci = stats.t.ppf(0.975, (n - 1).clip(lower=1)) * sd / np.sqrt(n)
    return mean, ci


def add_excess(df, keys):
    orc = df[df.method == "Oracle (reference)"].set_index(keys)["viol"].rename("viol_orc")
    d = df.join(orc, on=keys)
    d["excess_viol"] = d["viol"] - d["viol_orc"]
    return d


main = pd.read_csv(R + "raw_main.csv")
sweep = pd.read_csv(R + "raw_sweep.csv")
bands = pd.read_csv(R + "raw_bands.csv")
noise = pd.read_csv(R + "raw_noise.csv")
timing = pd.read_csv(R + "timing_size.csv")
hp = pd.read_csv(R + "hyperparams.csv")
imp = pd.read_csv(R + "feature_importance.csv")
conf = json.load(open(R + "confusion_counts.json", encoding="utf-8"))
n_seeds = main.seed.nunique()
main = add_excess(main, ["seed", "regime", "testset"])
sweep = add_excess(sweep, ["seed", "regime", "N"])
bands = add_excess(bands, ["seed", "regime", "band"])
noise_o = main[(main.method == "Oracle (reference)") & (main.testset.str.startswith("All"))][["seed", "regime", "viol"]].rename(columns={"viol": "viol_orc"})
noise = noise.merge(noise_o, on=["seed", "regime"]); noise["excess_viol"] = noise["viol"] - noise["viol_orc"]


# ---------------------------------------------------------------- Fig 1: load sweep
def line_panel(ax, df, regime, col, methods, ylabel, title=None, shade=True, scale=1.0, zero=False):
    d = df[df.regime == regime]
    mean, ci = agg(d, ["method", "N"], [col])
    for m in methods:
        x = mean.loc[m].index.values; y = mean.loc[m][col].values * scale; c = ci.loc[m][col].values * scale
        st = style(m)
        ax.plot(x, y, color=st["color"], ls=st["ls"], marker=st["marker"], ms=5, lw=1.6, label=SHORT[m], zorder=3)
        ax.fill_between(x, y - c, y + c, color=st["color"], alpha=0.13, lw=0)
    if shade and regime == R1:
        ax.axvspan(55, 105, color="#f2f2f2", zorder=0)
    ax.set_xlabel("Active users N"); ax.set_ylabel(ylabel)
    if title: ax.set_title(title, loc="left", fontsize=9.5, color=INK)
    if zero: ax.axhline(0, color="#999", lw=0.8)
    ax.set_xticks(range(10, 101, 10))


sw_methods = MAIN7 + ["Oracle (reference)", "Static A5 (100%)"]
fig, axs = plt.subplots(2, 3, figsize=(13, 7.2))
spec = [("resource", "Mean allocated resources (fraction)", "(a) Resource usage", 1),
        ("qos_sat", "QoS satisfaction rate (%)", "(b) QoS satisfaction", 100),
        ("lat_mean", "Mean latency (ms)", "(c) Latency", 1),
        ("thr_mbps", "Mean throughput (Mbps)", "(d) Throughput", 1),
        ("loss_pct", "Mean packet loss (%)", "(e) Packet loss", 1),
        ("under_rate", "Under-allocation rate (%)", "(f) Chose less than oracle", 100)]
for ax, (c, yl, t, sc) in zip(axs.ravel(), spec):
    line_panel(ax, sweep, R1, c, sw_methods, yl, t, scale=sc)
axs[0, 0].text(77, axs[0, 0].get_ylim()[0] + 0.03, "outside training range", ha="center", fontsize=8, color=INK2)
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=9, fontsize=8.5, handlelength=2.2)
fig.suptitle(f"Effect of traffic load: models trained on N = 10-50 users, tested at N = 10-100 (mean and 95% CI, {n_seeds} seeds)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.05, 1, 0.96)); fig.savefig(F + "fig1_load_sweep.png", dpi=170); _done(fig)

# ---------------------------------------------------------------- Fig 2: generalisation (excess violation)
g_methods = ["Rule: tuned thresholds", "Rule: capacity-aware", "DT (raw features)", "DT (normalised)", "RF (raw features)", "MLP (raw features)"]
fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.2), sharey=True)
for ax, rg, t in zip(axs, [R1, R2], ["(a) Trained on N = 10-50", "(b) Trained on N = 10-100"]):
    line_panel(ax, sweep, rg, "excess_viol", g_methods, "Extra QoS violation vs oracle (percentage points)", t, scale=100, zero=True)
axs[1].set_ylabel("")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=6, fontsize=8.5, handlelength=2.2)
fig.suptitle("Generalisation: extra QoS violations relative to the oracle (lower is better; mean, 95% CI)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.08, 1, 0.94)); fig.savefig(F + "fig2_generalisation.png", dpi=170); _done(fig)

# ---------------------------------------------------------------- Fig 3: trade-off scatter per scenario (overview + zoom)
scen = [("Low (10-20 users)", "Low: 10-20 users"), ("Medium (30-50 users)", "Medium: 30-50 users"),
        ("High (60-100 users) - unseen", "High: 60-100 users (unseen in training)")]
CLUSTER = ["Rule: capacity-aware", "DT (raw features)", "DT (normalised)", "RF (raw features)", "RF (normalised)",
           "MLP (raw features)", "Oracle (reference)"]
fig, axs = plt.subplots(2, 3, figsize=(14.5, 8.6))
d1 = main[main.regime == R1]
mean, ci = agg(d1, ["testset", "method"], ["resource", "viol"])
for j, (ts, title) in enumerate(scen):
    for row in (0, 1):
        ax = axs[row, j]
        meths = list(mean.loc[ts].index) if row == 0 else CLUSTER
        for m in meths:
            x, y = mean.loc[ts].loc[m, "resource"], mean.loc[ts].loc[m, "viol"] * 100
            cx, cy = ci.loc[ts].loc[m, "resource"], ci.loc[ts].loc[m, "viol"] * 100
            st = style(m)
            ax.errorbar(x, y, xerr=cx, yerr=cy, color=st["color"], marker=st["marker"],
                        ms=(11 if m == "Oracle (reference)" else 7) if row == 0 else (13 if m == "Oracle (reference)" else 8),
                        lw=1, ls="none", zorder=3, label=SHORT[m] if (row == 1 and j == 0) else None)
            if row == 0 and m not in CLUSTER:
                off = {"Rule: tuned thresholds": (8, -13), "DT (load-only)": (8, 6)}.get(m, (5, 4))
                ax.annotate(SHORT[m], (x, y), xytext=off, textcoords="offset points", fontsize=7.8, color=INK2)
        if row == 0:
            cxm = np.mean([mean.loc[ts].loc[m, "resource"] for m in CLUSTER]); cym = np.mean([mean.loc[ts].loc[m, "viol"] * 100 for m in CLUSTER])
            ax.annotate("capacity rule, DT, RF, MLP, oracle\n(overlap - see zoom below)", (cxm, cym), xytext=((0.45, 0.12) if j == 2 else (0.45, 0.33)), textcoords="axes fraction",
                        fontsize=7.8, color=INK2, ha="right", va="center",
                        arrowprops=dict(arrowstyle="-", color="#999", lw=0.8))
            ax.set_title(title, loc="left", fontsize=9.5)
        else:
            ax.set_title("zoom: best-performing group", loc="left", fontsize=9, color=INK2)
            ax.set_xlabel("Mean resource usage (fraction of carrier)")
    axs[0, j].set_xlabel("")
axs[0, 0].set_ylabel("QoS violation rate (%)"); axs[1, 0].set_ylabel("QoS violation rate (%)")
h, l = axs[1, 0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=7, fontsize=8.5)
fig.suptitle(f"Resource-vs-QoS trade-off, models trained on N = 10-50 (bottom-left is better; bars = 95% CI over {n_seeds} seeds)",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.04, 1, 0.95)); fig.savefig(F + "fig3_tradeoff_scenarios.png", dpi=170); _done(fig)

# ---------------------------------------------------------------- Fig 4: confusion matrices
cm_methods = ["Rule: tuned thresholds", "Rule: capacity-aware", "DT (raw features)", "RF (raw features)"]
fig, axs = plt.subplots(1, 4, figsize=(15, 4.0))
cmap = ListedColormap(plt.cm.Blues(np.linspace(0.05, 0.85, 256)))
for ax, m in zip(axs, cm_methods):
    cm = np.array(conf[f"{R1}|{m}"], float); cmn = cm / cm.sum(1, keepdims=True)
    ax.imshow(cmn, cmap=cmap, vmin=0, vmax=1); ax.grid(False)
    for i in range(5):
        for j in range(5):
            ax.text(j, i, f"{100*cmn[i,j]:.0f}", ha="center", va="center", fontsize=8.5,
                    color="white" if cmn[i, j] > 0.55 else INK)
    ax.set_xticks(range(5)); ax.set_xticklabels([f"A{i+1}" for i in range(5)]); ax.set_yticks(range(5)); ax.set_yticklabels([f"A{i+1}" for i in range(5)])
    ax.set_xlabel("Chosen action"); ax.set_title(SHORT[m], loc="left", fontsize=9.5)
axs[0].set_ylabel("Oracle action")
fig.suptitle(f"Confusion matrices on in-range test splits (row-normalised %, summed over {n_seeds} seeds); below diagonal = under-allocation",
             x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.92)); fig.savefig(F + "fig4_confusion.png", dpi=170); _done(fig)

# ---------------------------------------------------------------- Fig 5: noise robustness
n_methods = ["Rule: capacity-aware", "Rule: tuned thresholds", "DT (raw features)", "DT (normalised)", "RF (raw features)", "MLP (raw features)"]
d = noise[noise.regime == R1]
mean, ci = agg(d, ["method", "noise_mult"], ["excess_viol", "resource"])
fig, axs = plt.subplots(1, 2, figsize=(11, 4.1))
for ax, col, yl, sc in zip(axs, ["excess_viol", "resource"], ["Extra QoS violation vs oracle (pp)", "Mean resource usage (fraction)"], [100, 1]):
    for m in n_methods:
        x = mean.loc[m].index.values; y = mean.loc[m][col].values * sc; c = ci.loc[m][col].values * sc
        st = style(m); ax.plot(x, y, color=st["color"], marker=st["marker"], ms=5, lw=1.6, label=SHORT[m])
        ax.fill_between(x, y - c, y + c, color=st["color"], alpha=0.13, lw=0)
    ax.set_xticks([0.5, 1, 2, 3]); ax.set_xticklabels(["0.5x\n(5%, 0.75 dB)", "1x (nominal)\n(10%, 1.5 dB)", "2x\n(20%, 3 dB)", "3x\n(30%, 4.5 dB)"], fontsize=8)
    ax.set_xlabel("Measurement noise on load and SINR (models trained at 1x)"); ax.set_ylabel(yl)
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, loc="lower center", ncol=6, fontsize=8.5, handlelength=2.2)
fig.suptitle("Reliability under noisier measurements (in-range test, mean and 95% CI)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.09, 1, 0.94)); fig.savefig(F + "fig5_noise_robustness.png", dpi=170); _done(fig)

# ---------------------------------------------------------------- Fig 6: quality vs computational cost
t1 = timing[timing.regime == R1].set_index("method")
allm = main[(main.regime == R1) & (main.testset.str.startswith("All"))]
mean, _ = agg(allm, ["method"], ["excess_viol", "macro_f1", "resource"])
fig, ax = plt.subplots(figsize=(8.6, 4.8))
for m in MAIN7 + ["DT (load-only)", "RF (normalised)", "Static A5 (100%)"]:
    if m not in t1.index:
        continue
    row = t1.loc[m]
    x = row["infer_single_us_sklearn"] if not np.isnan(row.get("infer_single_us_sklearn", np.nan)) else row["infer_single_us_pure_python"]
    y = mean.loc[m, "excess_viol"] * 100
    st = style(m); ax.scatter(x, y, color=st["color"], marker=st["marker"], s=55, zorder=3)
    if m not in ("DT (raw features)", "DT (normalised)", "RF (raw features)", "RF (normalised)", "MLP (raw features)"):
        ax.annotate(SHORT[m], (x, y), xytext=(5, 4), textcoords="offset points", fontsize=8, color=INK2)
x = t1.loc["DT (raw features)", "infer_single_us_pure_python"]; y = mean.loc["DT (raw features)", "excess_viol"] * 100
ax.scatter(x, y, facecolor="none", edgecolor=COL["DT (raw features)"], marker="o", s=70, zorder=3, lw=1.5)
ax.annotate("DT hand-coded\n(pure Python)", (x, y), xytext=(6, -22), textcoords="offset points", fontsize=8, color=INK2)
ax.annotate("DT, DT-norm", (80, 1.0), xytext=(0, 26), textcoords="offset points", fontsize=8, color=INK2, ha="center")
ax.annotate("MLP", (135, 0.9), xytext=(14, 12), textcoords="offset points", fontsize=8, color=INK2)
ax.annotate("RF, RF-norm", (4800, 1.0), xytext=(0, 26), textcoords="offset points", fontsize=8, color=INK2, ha="center")
ax.set_xscale("log"); ax.set_xlabel("Time per single decision (microseconds, log scale)\nrules: pure Python; DT/RF/MLP: scikit-learn predict() call on one sample")
ax.set_ylabel("Extra QoS violation vs oracle (pp)")
ax.set_title("Decision quality vs per-decision computation (in-range test)", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F + "fig6_quality_vs_cost.png", dpi=170); _done(fig)

# ---------------------------------------------------------------- Fig 7: decision maps (N = 40)
ds = pd.read_csv(os.path.join(HERE, "data", "dataset_trained_N10-50_seed0.csv"))
tr = ds[ds.split == "train"]; va = ds[ds.split == "val"]
cols = ["N", "L_mbps", "sinr_db", "C5_mbps", "rho5"]
obs_tr = {c: tr[c].values for c in cols}; y_tr = tr["label"].values - 1
rf_, rt_, rc_ = M.RuleFixed(), M.RuleTuned().fit(obs_tr, y_tr), M.RuleCapacity().fit(obs_tr, y_tr)
p = ast.literal_eval(hp[(hp.seed == 0) & (hp.regime == R1) & (hp.method == "DT (raw features)")].params.iloc[0])
dt = DecisionTreeClassifier(random_state=0, **p).fit(tr[sim.FEATURES_ALL].values, y_tr)
Lg, Sg = np.meshgrid(np.linspace(0.5, 50, 120), np.linspace(0, 28, 90))
st = dict(N=np.full(Lg.size, 40), L=Lg.ravel() * 1e6, sinr=Sg.ravel())
orc = sim.oracle_labels(st, np.random.default_rng(5))
ob = sim.observe(st, np.random.default_rng(6), sig_l=0.0, sig_s=0.0)
maps = [("Oracle (true state)", orc["label"]), ("Fixed thresholds", rf_.predict(ob)), ("Tuned load-only", rt_.predict(ob)),
        ("Capacity-aware", rc_.predict(ob)), ("Decision tree", dt.predict(sim.feature_matrix(ob, sim.FEATURES_ALL)))]
cm5 = ListedColormap(["#84b9f3", "#519ced", "#257de0", "#1b64be", "#0f4a96"])
fig, axs = plt.subplots(1, 5, figsize=(16, 3.7), sharey=True)
for ax, (t, lab) in zip(axs, maps):
    ax.pcolormesh(Lg, Sg, lab.reshape(Lg.shape), cmap=cm5, vmin=-0.5, vmax=4.5, shading="auto"); ax.grid(False)
    ax.set_title(t, loc="left", fontsize=9.5); ax.set_xlabel("Offered load (Mbps)")
axs[0].set_ylabel("Cell SINR (dB)")
fig.legend([plt.Rectangle((0, 0), 1, 1, color=c) for c in cm5.colors], [f"A{i+1} ({int(a*100)}%)" for i, a in enumerate(sim.ACTIONS)],
           loc="lower center", ncol=5, fontsize=8.5)
fig.suptitle("Decision maps at N = 40 users (noise-free inputs): why SINR matters for the choice of allocation", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0.07, 1, 0.93)); fig.savefig(F + "fig7_decision_maps.png", dpi=170); _done(fig)

# ---------------------------------------------------------------- Fig 8: illustrative small tree
small = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50, random_state=0).fit(tr[sim.FEATURES_ALL].values, y_tr)
fig, ax = plt.subplots(figsize=(17, 5.6)); ax.grid(False)
plot_tree(small, feature_names=["N", "L (Mbps)", "SINR (dB)", "C5 (Mbps)"], class_names=[f"A{i+1}" for i in range(5)],
          impurity=False, proportion=True, rounded=True, fontsize=7, precision=2, ax=ax)
ax.set_title("Illustrative depth-3 decision tree (interpretable; the evaluated tree is deeper, see tables)", loc="left", fontsize=10.5)
fig.tight_layout(); fig.savefig(F + "fig8_small_tree.png", dpi=170); _done(fig)

# ---------------------------------------------------------------- Tables
def pm(m, c, fmt="{:.3f}"):
    return (fmt + " ± " + fmt).format(m, c)


def table(df, keys_rows, rows_order, cols, fmts, regime=None):
    mean, ci = agg(df, keys_rows, cols)
    out = []
    for idx in rows_order:
        r = dict(zip(keys_rows, idx if isinstance(idx, tuple) else (idx,)))
        for c, f in zip(cols, fmts):
            r[c] = pm(mean.loc[idx, c] * f[1], ci.loc[idx, c] * f[1], f[0])
        out.append(r)
    return pd.DataFrame(out)


order = ["Static A5 (100%)", "Static A3 (60%)", "Rule: fixed thresholds", "Rule: tuned thresholds", "Rule: capacity-aware",
         "DT (raw features)", "DT (normalised)", "DT (load-only)", "RF (raw features)", "RF (normalised)", "MLP (raw features)", "Oracle (reference)"]
cols = ["resource", "qos_sat", "excess_viol", "lat_mean", "thr_mbps", "loss_pct", "under_rate", "over_rate", "macro_f1"]
fm = [("{:.3f}", 1), ("{:.1f}", 100), ("{:.1f}", 100), ("{:.1f}", 1), ("{:.2f}", 1), ("{:.2f}", 1), ("{:.1f}", 100), ("{:.1f}", 100), ("{:.3f}", 1)]
hdr = {"resource": "Resource", "qos_sat": "QoS sat. %", "excess_viol": "Extra viol. pp", "lat_mean": "Latency ms", "thr_mbps": "Thr. Mbps",
       "loss_pct": "Loss %", "under_rate": "Under %", "over_rate": "Over %", "macro_f1": "Macro-F1"}
md = [f"# Summary tables (mean ± 95% CI over {n_seeds} seeds)\n",
      "Columns: Resource = mean allocated fraction of the 20 MHz carrier; QoS sat. = % of samples meeting latency <= 50 ms, loss <= 1%, throughput target; "
      "Extra viol. = QoS violation rate minus the oracle's (percentage points; the oracle itself cannot avoid violations when the state is infeasible); "
      "Under/Over = % of decisions below/above the oracle action; Macro-F1 vs oracle labels.\n"]
for rg in [R1, R2]:
    tests = ["All (own test split)", "Low (10-20 users)", "Medium (30-50 users)"] + (["High (60-100 users) - unseen"] if rg == R1 else ["High (60-100 users)"])
    for ts in tests:
        d = main[(main.regime == rg) & (main.testset == ts)]
        t = table(d, ["method"], order, cols, fm).rename(columns=hdr)
        n = int(d[d.method == "Oracle (reference)"].n.mean()); inf = 100 * d[d.method == "Oracle (reference)"].infeasible_share.mean()
        md.append(f"\n## Regime: {rg} | Test set: {ts}  (n ≈ {n} per seed; infeasible states ≈ {inf:.1f}%)\n")
        md.append(t.to_markdown(index=False))
        t.to_csv(R + f"table_main__{rg.replace(' ','_').replace('=','')}__{ts.split(' (')[0].replace(' ','_')}.csv", index=False)

md.append("\n## Link-quality bands (own test split)\n")
for rg in [R1, R2]:
    for b in [x[0] for x in [("Poor SINR 0-8 dB",), ("Medium SINR 8-18 dB",), ("Good SINR 18-28 dB",)]]:
        d = bands[(bands.regime == rg) & (bands.band == b)]
        sel = ["Rule: fixed thresholds", "Rule: tuned thresholds", "Rule: capacity-aware", "DT (raw features)", "RF (raw features)", "MLP (raw features)", "Oracle (reference)"]
        t = table(d, ["method"], sel, ["resource", "qos_sat", "excess_viol", "under_rate", "macro_f1"],
                  [("{:.3f}", 1), ("{:.1f}", 100), ("{:.1f}", 100), ("{:.1f}", 100), ("{:.3f}", 1)]).rename(columns=hdr)
        md.append(f"\n### {rg} | {b}\n"); md.append(t.to_markdown(index=False))

md.append("\n## Measurement-noise robustness (in-range test, trained at 1x noise)\n")
d = noise[noise.regime == R1]
rows = []
for m in n_methods:
    r = {"method": m}
    mean, ci = agg(d[d.method == m], ["noise_mult"], ["excess_viol"])
    for k in [0.5, 1.0, 2.0, 3.0]:
        r[f"{k}x"] = pm(mean.loc[k, "excess_viol"] * 100, ci.loc[k, "excess_viol"] * 100, "{:.1f}")
    rows.append(r)
md.append("Extra QoS violation vs oracle (pp):\n"); md.append(pd.DataFrame(rows).to_markdown(index=False))

md.append("\n## Computational cost and model size (seed 0, in-range regime)\n")
tc = timing[timing.regime == R1][["method", "infer_single_us_pure_python", "infer_single_us_sklearn", "infer_batch_us_per_sample", "fit_seconds", "pickle_kB", "depth", "nodes", "leaves", "n_trees", "nn_params", "params"]]
md.append(tc.round(2).to_markdown(index=False))
tc.round(3).to_csv(R + "table_timing_size.csv", index=False)

md.append("\n## Selected hyper-parameters (mode over seeds) and feature importance\n")
hpm = hp[hp.params.notna()].groupby(["regime", "method"]).params.agg(lambda s: s.value_counts().index[0] + f"  ({s.value_counts().iloc[0]}/{len(s)} seeds)").reset_index()
md.append(hpm.to_markdown(index=False))
im = imp.groupby(["regime", "method"])[["N", "L_mbps", "sinr_db", "C5_mbps"]].mean().round(3).reset_index()
md.append("\nMean feature importance:\n"); md.append(im.to_markdown(index=False))
open(R + "summary_tables.md", "w", encoding="utf-8").write("\n".join(md))
print("figures + tables written")
