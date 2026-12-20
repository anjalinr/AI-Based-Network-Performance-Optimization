"""Calibration checks required before freezing the spec:
 1. all five actions occur in the training range (label balance)
 2. which QoS constraint is binding (latency vs loss vs throughput)
 3. the 60-100 user range is not trivially 'A5 everywhere'
 4. how much unavoidable violation (infeasible) there is
"""
import sys
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import sim

rng = np.random.default_rng(0)
names = ["A1", "A2", "A3", "A4", "A5"]
out = []
for tag, lo, hi in [("train 10-50", 10, 50), ("Low 10-20", 10, 20), ("Medium 30-50", 30, 50),
                    ("High 60-100", 60, 100)]:
    st = sim.generate_states(12000, lo, hi, rng)
    o = sim.oracle_labels(st, rng)
    lab = o["label"]
    dist = np.bincount(lab, minlength=5) / len(lab)
    infeas = 1 - o["feasible"].mean()
    # binding constraint: for feasible samples with label>0, which constraint fails at label-1
    feas = o["feasible"] & (lab > 0)
    idx = np.where(feas)[0]
    prev = lab[idx] - 1
    fail_lat = 1 - o["p_lat"][idx, prev]
    fail_loss = 1 - o["p_loss"][idx, prev]
    lat_bound = np.mean(fail_lat > fail_loss)
    loss_bound = np.mean(fail_loss > fail_lat)
    tie = np.mean(fail_lat == fail_loss)
    L = st["L"] / 1e6
    out.append(dict(set=tag, **{n: round(100 * d, 1) for n, d in zip(names, dist)},
                    infeasible_pct=round(100 * infeas, 1),
                    lat_bind_pct=round(100 * lat_bound, 1), loss_bind_pct=round(100 * loss_bound, 1),
                    tie_pct=round(100 * tie, 1),
                    mean_L_mbps=round(L.mean(), 1), max_L_mbps=round(L.max(), 1)))
df = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(df.to_string(index=False))

# is the throughput constraint ever the unique reason for failure?
st = sim.generate_states(20000, 10, 100, rng)
for ai, a in enumerate(sim.ACTIONS):
    lat, loss, thr, ok, okl, okp = sim.perf(a, st["N"], st["L"], st["sinr"])
    thr_ok = thr >= 0.99 * np.minimum(st["L"], sim.P["T_TARGET"])
    uniq = np.mean(~thr_ok & okl & okp)
    print(f"{names[ai]}: throughput constraint uniquely violated in {100*uniq:.3f}% of states; "
          f"violated while loss ok in {100*np.mean(~thr_ok & okp):.3f}%")

# how a tree trained on N<=50 would see the test range: share of High samples whose
# load exceeds the training maximum, and oracle class mix by SINR band in High
st = sim.generate_states(12000, 60, 100, rng)
o = sim.oracle_labels(st, rng)
print("High: share with L > 50 Mbps (above max training load ~50):",
      round(100 * np.mean(st["L"] / 1e6 > 50), 1))
for lo, hi in [(0, 8), (8, 18), (18, 28)]:
    m = (st["sinr"] >= lo) & (st["sinr"] < hi)
    print(f"High, SINR {lo}-{hi} dB:", np.round(np.bincount(o["label"][m], minlength=5) / m.sum() * 100, 1),
          "infeasible %", round(100 * (1 - o["feasible"][m].mean()), 1))
df.to_csv("results/calibration.csv", index=False)
