"""Run all experiments for several seeds and save raw results.
usage: python run_all.py N_SEEDS
Experiments
  regime 'in-range' : train/val/test (70/15/15) on N in [10,50]
        tests : in-range test split (Low 10-20, Medium 30-50, all), fresh HIGH 60-100 (extrapolation)
  regime 'full'     : train/val/test (70/15/15) on N in [10,100]  (Low, Medium, High from its test split)
  load sweep (N=10..100), link-quality bands, measurement-noise robustness, timing/size.
"""
import sys, time, json, pickle, bisect
import numpy as np
import pandas as pd
import sim
import methods as M

N_SEEDS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
SWEEP_N = list(range(10, 101, 10))
NOISE_MULT = [0.5, 1.0, 2.0, 3.0]
BANDS = [("Poor SINR 0-8 dB", 0, 8), ("Medium SINR 8-18 dB", 8, 18), ("Good SINR 18-28 dB", 18, 28.01)]
A = sim.ACTIONS


def make_testset(state, rng, label=None, feasible=None, obs=None):
    """Attach noisy observation, one stochastic realisation (shared by all methods),
    performance of every action under that realisation, and oracle labels."""
    if label is None:
        o = sim.oracle_labels(state, rng)
        label, feasible = o["label"], o["feasible"]
    obs = obs if obs is not None else sim.observe(state, rng)
    real = sim.realization(state, rng)
    lat, loss, thr, ok, _, _ = sim.perf_all_actions(state["N"], real["L"], real["sinr"])
    return dict(state=state, obs=obs, label=label, feasible=feasible, lat=lat, loss=loss, thr=thr, ok=ok)


def subset(d, m):
    return {k: (subset(v, m) if isinstance(v, dict) else v[m]) for k, v in d.items()}


def metrics(ts, idx, mask=None):
    if mask is not None:
        ts = subset(ts, mask); idx = idx[mask]
    n = len(idx); r = np.arange(n)
    ok = ts["ok"][r, idx]; lat = ts["lat"][r, idx]
    a_sel, a_orc = A[idx], A[ts["label"]]
    feas = ts["feasible"]
    f1 = M.fast_macro_f1(ts["label"], idx)
    return dict(n=n, resource=a_sel.mean(), qos_sat=ok.mean(), viol=1 - ok.mean(),
                viol_feasible=(1 - ok[feas]).mean() if feas.any() else np.nan,
                lat_mean=lat.mean(), lat_median=np.median(lat), lat_p95=np.percentile(lat, 95),
                thr_mbps=(ts["thr"][r, idx] / 1e6).mean(), loss_pct=100 * ts["loss"][r, idx].mean(),
                under_rate=(idx < ts["label"]).mean(), over_rate=(idx > ts["label"]).mean(),
                extra_res=(a_sel - a_orc).mean(), mae_levels=np.abs(idx - ts["label"]).mean(),
                acc=(idx == ts["label"]).mean(), macro_f1=f1, infeasible_share=1 - feas.mean())


def timing_and_size(models, obs_test, regime):
    """Per-decision inference time (single sample), batch time, model size."""
    rows = []
    n = len(obs_test["N"])
    x_idx = list(range(200))
    for m in models:
        row = dict(method=m.name)
        if isinstance(m, M.SkClassifier):
            if m.kind == "rf":
                m.model.set_params(n_jobs=1)
            X = m._X(obs_test)
            ts = []
            for i in x_idx:
                t0 = time.perf_counter_ns(); m.model.predict(X[i:i + 1]); ts.append(time.perf_counter_ns() - t0)
            row["infer_single_us_sklearn"] = np.median(ts) / 1e3
            t0 = time.perf_counter(); m.model.predict(X); row["infer_batch_us_per_sample"] = (time.perf_counter() - t0) / len(X) * 1e6
            row["fit_seconds"] = m.fit_seconds
            row["params"] = str(m.best_params)
            row["pickle_kB"] = len(pickle.dumps(m.model)) / 1024
            if m.kind == "dt":
                t = m.model.tree_
                row.update(depth=int(m.model.get_depth()), nodes=int(t.node_count), leaves=int(m.model.get_n_leaves()))
                cl, cr, ft, th = t.children_left.tolist(), t.children_right.tolist(), t.feature.tolist(), t.threshold.tolist()
                leaf_cls = t.value[:, 0, :].argmax(1).tolist()
                xs = X[:200].tolist()
                def walk(x):
                    node = 0
                    while cl[node] != -1:
                        node = cl[node] if x[ft[node]] <= th[node] else cr[node]
                    return leaf_cls[node]
                ts = []
                for x in xs:
                    t0 = time.perf_counter_ns(); walk(x); ts.append(time.perf_counter_ns() - t0)
                row["infer_single_us_pure_python"] = np.median(ts) / 1e3
            elif m.kind == "rf":
                trees = m.model.estimators_
                row.update(n_trees=len(trees), depth=int(max(t.get_depth() for t in trees)),
                           nodes=int(sum(t.tree_.node_count for t in trees)))
            else:
                row["nn_params"] = int(sum(c.size for c in m.model.coefs_) + sum(b.size for b in m.model.intercepts_))
        else:
            xs = [(float(a), float(b)) for a, b in zip(obs_test["L_mbps"][:200], obs_test["rho5"][:200])]
            ts = []
            if isinstance(m, M.RuleCapacity):
                th = m.theta; actl = A.tolist()
                def dec(x):
                    r = x[1] / th
                    return min(bisect.bisect_left(actl, r), 4)
            elif isinstance(m, M.RuleFixed):
                thl = m.thr.tolist()
                def dec(x):
                    return bisect.bisect_left(thl, x[0])
            else:
                def dec(x):
                    return m.idx
            for x in xs:
                t0 = time.perf_counter_ns(); dec(x); ts.append(time.perf_counter_ns() - t0)
            row["infer_single_us_pure_python"] = np.median(ts) / 1e3
            row["params"] = "theta=%.2f" % m.theta if isinstance(m, M.RuleCapacity) else (
                "thr=" + str(np.round(m.thr, 1).tolist()) if isinstance(m, M.RuleFixed) else "-")
        row["regime"] = regime
        rows.append(row)
    return rows


def main():
    rows_main, rows_sweep, rows_band, rows_noise, rows_hp, rows_imp = [], [], [], [], [], []
    conf = {}
    timing_rows = []
    t_start = time.time()
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(1000 + seed)
        # fresh shared test sets (independent of any training data)
        t_high = make_testset(sim.generate_states(6000, 60, 100, rng), rng)
        sweeps = {n: make_testset(sim.generate_states(1500, n, n, rng), rng) for n in SWEEP_N}
        for regime, (lo, hi, n_tot) in {"trained N=10-50": (10, 50, 24000), "trained N=10-100": (10, 100, 36000)}.items():
            st = sim.generate_states(n_tot, lo, hi, rng)
            orc = sim.oracle_labels(st, rng)
            obs = sim.observe(st, rng)
            perm = rng.permutation(n_tot)
            n_tr, n_va = int(0.70 * n_tot), int(0.15 * n_tot)
            i_tr, i_va, i_te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
            take = lambda d, ix: {k: v[ix] for k, v in d.items()}
            obs_tr, obs_va = take(obs, i_tr), take(obs, i_va)
            y_tr, y_va = orc["label"][i_tr], orc["label"][i_va]
            if seed == 0:   # save the dataset used for seed 0
                df = pd.DataFrame({**{"true_" + k: v for k, v in st.items()}, **obs,
                                   "label": orc["label"] + 1, "feasible": orc["feasible"]})
                df["split"] = "test"; df.loc[i_tr, "split"] = "train"; df.loc[i_va, "split"] = "val"
                df.to_csv(f"data/dataset_{regime.replace(' ', '_').replace('=', '')}_seed0.csv", index=False)
            models = M.build_methods(seed)
            for m in models:
                m.fit(obs_tr, y_tr, obs_va, y_va)
            for m in models:
                if isinstance(m, M.SkClassifier):
                    rows_hp.append(dict(seed=seed, regime=regime, method=m.name, val_macro_f1=m.val_f1,
                                        fit_seconds=m.fit_seconds, params=str(m.best_params)))
                    if m.kind in ("dt", "rf") and m.feats == sim.FEATURES_ALL:
                        rows_imp.append(dict(seed=seed, regime=regime, method=m.name,
                                             **dict(zip(m.feats, m.model.feature_importances_))))
                elif m.tuned:
                    rows_hp.append(dict(seed=seed, regime=regime, method=m.name, params=(
                        "theta=%.2f" % m.theta if isinstance(m, M.RuleCapacity) else str(np.round(m.thr, 2).tolist()))))
            ts_split = make_testset({k: v[i_te] for k, v in st.items()}, rng,
                                    label=orc["label"][i_te], feasible=orc["feasible"][i_te],
                                    obs={k: v[i_te] for k, v in obs.items()})
            N_te = ts_split["state"]["N"]
            testsets = [("All (own test split)", ts_split, None),
                        ("Low (10-20 users)", ts_split, N_te <= 20),
                        ("Medium (30-50 users)", ts_split, (N_te >= 30) & (N_te <= 50))]
            if regime == "trained N=10-50":
                testsets.append(("High (60-100 users) - unseen", t_high, None))
            else:
                testsets.append(("High (60-100 users)", ts_split, N_te >= 60))
            preds = {}
            for tname, ts, mask in testsets:
                for m in models + ["ORACLE"]:
                    idx = ts["label"].copy() if m == "ORACLE" else m.predict(ts["obs"])
                    name = "Oracle (reference)" if m == "ORACLE" else m.name
                    rows_main.append(dict(seed=seed, regime=regime, testset=tname, method=name, **metrics(ts, idx, mask)))
                    if tname.startswith("All") and m != "ORACLE":
                        preds[name] = idx
            for name, idx in preds.items():   # confusion matrices (own test split), summed over seeds
                cm = np.bincount(ts_split["label"] * 5 + idx, minlength=25).reshape(5, 5)
                key = f"{regime}|{name}"
                conf[key] = conf.get(key, 0) + cm
            # load sweep
            for nn, ts in sweeps.items():
                for m in models + ["ORACLE"]:
                    idx = ts["label"].copy() if m == "ORACLE" else m.predict(ts["obs"])
                    name = "Oracle (reference)" if m == "ORACLE" else m.name
                    rows_sweep.append(dict(seed=seed, regime=regime, N=nn, method=name, **metrics(ts, idx)))
            # link-quality bands (own test split)
            for bname, lo_s, hi_s in BANDS:
                mask = (ts_split["state"]["sinr"] >= lo_s) & (ts_split["state"]["sinr"] < hi_s)
                for m in models + ["ORACLE"]:
                    idx = ts_split["label"].copy() if m == "ORACLE" else m.predict(ts_split["obs"])
                    name = "Oracle (reference)" if m == "ORACLE" else m.name
                    rows_band.append(dict(seed=seed, regime=regime, band=bname, method=name, **metrics(ts_split, idx, mask)))
            # measurement-noise robustness (same true states / same realisation, noisier features)
            for mult in NOISE_MULT:
                obs_n = sim.observe(ts_split["state"], rng, sig_l=sim.P["SIG_MEAS_L"] * mult, sig_s=sim.P["SIG_MEAS_S"] * mult)
                ts_n = dict(ts_split, obs=obs_n)
                for m in models:
                    rows_noise.append(dict(seed=seed, regime=regime, noise_mult=mult, method=m.name,
                                           **metrics(ts_n, m.predict(obs_n))))
            if seed == 0:
                timing_rows += timing_and_size(models, ts_split["obs"], regime)
        print(f"seed {seed} done  ({time.time() - t_start:.0f}s)", flush=True)
        pd.DataFrame(rows_main).to_csv("results/raw_main.csv", index=False)
    pd.DataFrame(rows_main).to_csv("results/raw_main.csv", index=False)
    pd.DataFrame(rows_sweep).to_csv("results/raw_sweep.csv", index=False)
    pd.DataFrame(rows_band).to_csv("results/raw_bands.csv", index=False)
    pd.DataFrame(rows_noise).to_csv("results/raw_noise.csv", index=False)
    pd.DataFrame(rows_hp).to_csv("results/hyperparams.csv", index=False)
    pd.DataFrame(rows_imp).to_csv("results/feature_importance.csv", index=False)
    pd.DataFrame(timing_rows).to_csv("results/timing_size.csv", index=False)
    json.dump({k: v.tolist() for k, v in conf.items()}, open("results/confusion_counts.json", "w"))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
