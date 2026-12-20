"""Validate the analytic M/M/1/K formulas used in sim.py against an
event-driven simulation of the same queue (FIFO, finite capacity K)."""
import collections, sys
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
from sim import mm1k

K = 100
MU = 1000.0           # packets/s
N_PKT = 400_000
rows = []
N_SEEDS = 6
for rho in [0.5, 0.8, 0.9, 0.95, 1.0, 1.1, 1.5, 3.0]:
    lam = rho * MU
    ps, ws = [], []
    for seed in range(N_SEEDS):
        rng = np.random.default_rng(100 + seed)
        arr = np.cumsum(rng.exponential(1 / lam, N_PKT))
        svc = rng.exponential(1 / MU, N_PKT)
        dep = collections.deque()
        last_dep = 0.0
        dropped = 0
        soj = []
        for t, s in zip(arr, svc):
            while dep and dep[0] <= t:
                dep.popleft()
            if len(dep) >= K:
                dropped += 1
                continue
            start = max(t, last_dep)
            last_dep = start + s
            dep.append(last_dep)
            soj.append(last_dep - t)
        ps.append(dropped / N_PKT); ws.append(np.mean(soj) * 1e3)
    p_sim = float(np.mean(ps)); w_sim = float(np.mean(ws))
    p_se = float(np.std(ps, ddof=1) / np.sqrt(N_SEEDS)); w_se = float(np.std(ws, ddof=1) / np.sqrt(N_SEEDS))
    p_th, l_th = mm1k(np.array(rho), K)
    w_th = float(l_th / (lam * (1 - p_th))) * 1e3
    rows.append(dict(rho=rho, loss_theory=float(p_th), loss_sim=p_sim, loss_sim_se=p_se,
                     delay_ms_theory=w_th, delay_ms_sim=w_sim, delay_sim_se=w_se,
                     delay_rel_err_pct=100 * (w_sim - w_th) / w_th))
df = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print(df.round(5).to_string(index=False))
df.to_csv("results/queue_validation.csv", index=False)
