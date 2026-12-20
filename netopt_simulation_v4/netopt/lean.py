"""Helper functions used by the notebook: test-set construction, metrics, timing, one full run for one seed."""
import time, pickle, bisect
import numpy as np
import pandas as pd
import sim
import methods as M

A = sim.ACTIONS
SWEEP_N = list(range(10, 101, 10))
TRAIN_RANGE = (10, 50)
N_TRAIN_TOTAL = 8000
N_HIGH = 1500            # unseen high-load test states (N = 60-100)
N_SWEEP = 200            # states per user count in the load sweep
N_HELD = 800             # held-out-session test states (N = 10-50)
SCENARIO_NAMES = ["Low load (N=10-20)", "Medium load (N=30-50)", "High load (N=60-100, unseen)", "Held-out sessions (N=10-50)"]


def make_testset(state, rng, label=None, feasible=None, obs=None):
    """Noisy observation + ONE stochastic realisation shared by all methods + oracle label."""
    if label is None:
        o = sim.oracle_labels(state, rng)
        label, feasible = o["label"], o["feasible"]
    obs = obs if obs is not None else sim.observe(state, rng)
    lat, loss, thr, ok = sim.evaluate(state, rng)
    return dict(state=state, obs=obs, label=label, feasible=feasible, lat=lat, loss=loss, thr=thr, ok=ok)


def subset(d, m):
    return {k: (subset(v, m) if isinstance(v, dict) else v[m]) for k, v in d.items()}


def metrics(ts, idx, mask=None):
    """Network metrics and model metrics of a decision vector idx (0..4) on a test set."""
    if mask is not None:
        ts = subset(ts, mask); idx = idx[mask]
    n = len(idx); r = np.arange(n)
    ok = ts["ok"][r, idx]
    a_sel, a_orc = A[idx], A[ts["label"]]
    return {
        "samples": n,
        "allocated_share": a_sel.mean(),
        "qos_satisfaction": ok.mean(),
        "qos_gap_vs_oracle_pp": 100 * (ts["ok"][r, ts["label"]].mean() - ok.mean()),
        "est_latency_ms": ts["lat"][r, idx].mean(),
        "throughput_mbps": (ts["thr"][r, idx] / 1e6).mean(),
        "loss_percent": 100 * ts["loss"][r, idx].mean(),
        "under_allocation": (idx < ts["label"]).mean(),
        "over_allocation": (idx > ts["label"]).mean(),
        "accuracy": (idx == ts["label"]).mean(),
        "within_one_level": (np.abs(idx - ts["label"]) <= 1).mean(),
        "macro_f1": M.fast_macro_f1(ts["label"], idx),
        "infeasible_share": 1 - ts["feasible"].mean(),
    }


def split_dataset(n, rng):
    perm = rng.permutation(n)
    n_tr, n_va = int(0.70 * n), int(0.15 * n)
    return perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]


def take(d, ix):
    return {k: v[ix] for k, v in d.items()}


def timing_and_size(rule_fixed, rule_cap, dt, obs_test, n_rep=200):
    """Median per-decision time (one sample at a time) and model size."""
    L = obs_test["L_mbps"][:n_rep].tolist(); rho = obs_test["rho5"][:n_rep].tolist()
    X = sim.feature_matrix(obs_test, dt.feats)
    thl, actl, th = rule_fixed.thr.tolist(), A.tolist(), rule_cap.theta
    t = dt.model.tree_
    cl, cr, ft, tt = t.children_left.tolist(), t.children_right.tolist(), t.feature.tolist(), t.threshold.tolist()
    leaf = t.value[:, 0, :].argmax(1).tolist()

    def walk(x):
        node = 0
        while cl[node] != -1:
            node = cl[node] if x[ft[node]] <= tt[node] else cr[node]
        return leaf[node]

    def med(fn, args):
        ts = []
        for a in args:
            t0 = time.perf_counter_ns(); fn(a); ts.append(time.perf_counter_ns() - t0)
        return np.median(ts) / 1e3

    rows = [
        dict(method="Fixed-threshold rule", inference_us=med(lambda l: bisect.bisect_left(thl, l), L),
             size_kB=0.1, trainable_parameters=4, training_seconds=0.0),
        dict(method="Capacity-aware rule", inference_us=med(lambda r: min(bisect.bisect_left(actl, r / th), 4), rho),
             size_kB=0.1, trainable_parameters=1, training_seconds=np.nan),
        dict(method="Decision Tree (plain Python tree walk)", inference_us=med(walk, X[:n_rep].tolist()),
             size_kB=len(pickle.dumps(dt.model)) / 1024, trainable_parameters=int(t.node_count), training_seconds=dt.fit_seconds),
        dict(method="Decision Tree (scikit-learn predict)", inference_us=med(lambda x: dt.model.predict(x.reshape(1, -1)), list(X[:n_rep])),
             size_kB=len(pickle.dumps(dt.model)) / 1024, trainable_parameters=int(t.node_count), training_seconds=dt.fit_seconds),
    ]
    return pd.DataFrame(rows)


def make_tests(test, t_high, t_held):
    """The four operating scenarios: name -> (test set, mask of states used)."""
    N = test["state"]["N"]
    allm = lambda ts: np.ones(len(ts["label"]), bool)
    return {SCENARIO_NAMES[0]: (test, (N >= 10) & (N <= 20)),
            SCENARIO_NAMES[1]: (test, (N >= 30) & (N <= 50)),
            SCENARIO_NAMES[2]: (t_high, allm(t_high)),
            SCENARIO_NAMES[3]: (t_held, allm(t_held))}


def scenario_table(models, tests, **extra):
    rows = []
    for sc, (ts, mask) in tests.items():
        for m in models:
            rows.append(dict(**extra, scenario=sc, method=m.name, **metrics(ts, m.predict(ts["obs"]), mask)))
        rows.append(dict(**extra, scenario=sc, method="Oracle (reference)", **metrics(ts, ts["label"], mask)))
    return pd.DataFrame(rows)


def sweep_table(models, sweeps, **extra):
    rows = []
    for n, ts in sweeps.items():
        for m in models:
            rows.append(dict(**extra, users=n, method=m.name, **metrics(ts, m.predict(ts["obs"]))))
        rows.append(dict(**extra, users=n, method="Oracle (reference)", **metrics(ts, ts["label"])))
    return pd.DataFrame(rows)


def run_seed(seed):
    """Whole experiment for one seed. Returns (scenario table, sweep table)."""
    rng = np.random.default_rng(1000 + seed)
    pools = sim.split_sessions(rng)                       # measured sessions: 70 % for training, 30 % held out
    (s_tr, s_ho), (c_tr, c_ho) = pools["stream"], pools["cqi"]
    t_high = make_testset(sim.generate_states(N_HIGH, 60, 100, rng, s_tr, c_tr), rng)
    sweeps = {n: make_testset(sim.generate_states(N_SWEEP, n, n, rng, s_tr, c_tr), rng) for n in SWEEP_N}
    t_held = make_testset(sim.generate_states(N_HELD, TRAIN_RANGE[0], TRAIN_RANGE[1], rng, s_ho, c_ho), rng)
    st = sim.generate_states(N_TRAIN_TOTAL, *TRAIN_RANGE, rng, s_tr, c_tr)
    orc = sim.oracle_labels(st, rng)
    obs = sim.observe(st, rng)
    i_tr, i_va, i_te = split_dataset(N_TRAIN_TOTAL, rng)
    obs_tr, obs_va, obs_te = take(obs, i_tr), take(obs, i_va), take(obs, i_te)
    y_tr, y_va = orc["label"][i_tr], orc["label"][i_va]
    fixed = M.RuleFixed().fit()
    cap = M.RuleCapacity().fit(obs_tr, y_tr)
    dt = M.DecisionTreeModel(seed=seed).fit(obs_tr, y_tr, obs_va, y_va)
    models = [fixed, cap, dt]
    test = make_testset(take(st, i_te), rng, label=orc["label"][i_te], feasible=orc["feasible"][i_te], obs=obs_te)
    tests = make_tests(test, t_high, t_held)
    return scenario_table(models, tests, seed=seed), sweep_table(models, sweeps, seed=seed)
