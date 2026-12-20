"""
sim.py - Measurement-driven, simplified single-cell 5G system-level resource-allocation model.

What is measured and what is modelled
  Measured (Irish operator 5G dataset, Raca et al., ACM MMSys 2020, stored in real_traces.npz;
  5G-mode records only, continuous segments only, see prepare_real_data.py):
    * per-second application-layer download rate of video-streaming sessions (Netflix, Amazon Prime).
      It is replayed as the traffic-intensity trace of each user (a proxy for the offered traffic,
      because the original rate was itself shaped by the operator's network and the video player)
    * per-second CQI reports of the sessions: every user follows its own measured CQI trace
  Modelled (documented assumptions, see PARAMS):
    * 3GPP TS 38.214 CQI -> spectral-efficiency table (Table 5.2.2.1-2)
    * an 80 MHz NR carrier, 20 % control/reference-signal overhead
    * time-stepped scheduler: equal resource share among users with queued data, work-conserving,
      limited to the carrier fraction chosen by the action (20/40/60/80/100 %)
    * per-user drop-tail buffers, Poisson packet arrivals at the replayed rate
  No PRB grid, HARQ, BLER or neighbouring-cell interference is modelled.
  Outputs per (network state, action): estimated mean latency (queueing delay from Little's law plus a fixed delay),
  packet loss and throughput.
  QoS satisfied  <=>  estimated mean latency <= 50 ms  and  loss <= 1 %.
"""
import os
import numpy as np
from numba import njit, prange

HERE = os.path.dirname(os.path.abspath(__file__))

PARAMS = dict(
    B_TOTAL=80e6,        # Hz, NR carrier bandwidth (80 MHz is a standard NR channel width)
    OVERHEAD=0.80,       # share of resources left for user data (control, reference signals)
    PKT_BITS=12000,      # 1500-byte packets
    BUF_BITS=4.0e6,      # per-user drop-tail buffer (bits), 500 kB
    D0_MS=5.0,           # fixed delay: slot timing, processing, backhaul
    D_MAX_MS=50.0,       # QoS: mean latency target
    P_MAX=0.01,          # QoS: packet loss target
    DT=0.01,             # s, scheduler time step
    T_STEPS=300,         # steps simulated per run (3 s)
    BURN_STEPS=50,       # first steps discarded (queues start empty)
    RATE_CAP=50e6,       # bit/s, cap on one user's offered rate (device / radio limit)
    SIG_MEAS_L=0.10,     # measurement error of the load (log-normal sigma)
    SIG_MEAS_C=0.30,    # measurement error of the mean CQI
    REPS=12,             # traffic/link realisations used to decide the best action
    P_SAT=10 / 12,       # best action = smallest one meeting QoS in at least 10 of 12 realisations
    NOMINAL_CQI=11.0,    # CQI assumed by the fixed-threshold rule
)
P = PARAMS
ACTIONS = np.array([0.2, 0.4, 0.6, 0.8, 1.0])           # A1..A5: share of the carrier

# 3GPP TS 38.214 Table 5.2.2.1-2 (CQI table 1): spectral efficiency in bit/s/Hz, index = CQI (0 = out of range)
CQI_SE = np.array([0.0, 0.1523, 0.2344, 0.3770, 0.6016, 0.8770, 1.1758, 1.4766, 1.9141,
                   2.4063, 2.7305, 3.3223, 3.9023, 4.5234, 5.1152, 5.5547])

# ------------------------------------------------------------------ real traces
_z = np.load(os.path.join(HERE, "real_traces.npz"))
STREAM = np.nan_to_num(np.minimum(_z["stream_rate_bps"], P["RATE_CAP"]), nan=0.0)   # replayed traffic traces
STREAM_LEN = _z["stream_len"].astype(np.int64)
CQI_SER = np.nan_to_num(_z["cqi"], nan=0.0).astype(np.int64)
CQI_LEN = _z["cqi_len"].astype(np.int64)
STREAM_MEAN = np.array([STREAM[i, :STREAM_LEN[i]].mean() for i in range(len(STREAM_LEN))])   # bit/s
COND_MEAN_CQI = np.array([CQI_SER[i, :CQI_LEN[i]].mean() for i in range(len(CQI_LEN))])


# ------------------------------------------------------------------ link and capacity
def se_from_cqi(cqi):
    """Spectral efficiency for a (possibly fractional) CQI by linear interpolation of the 3GPP table."""
    return np.interp(cqi, np.arange(16), CQI_SE)


def capacity(a, cqi_mean):
    """Carrier capacity in bit/s at resource share a if every user had CQI = cqi_mean."""
    return a * P["B_TOTAL"] * P["OVERHEAD"] * se_from_cqi(cqi_mean)


# ------------------------------------------------------------------ time-stepped scheduler (numba)
@njit(cache=True)
def _u01(st):
    x = st[0]
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    st[0] = x
    return float((x * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True)
def _poisson(lam, st):
    if lam <= 0.0:
        return 0.0
    if lam < 20.0:
        L = np.exp(-lam)
        k = 0
        p = _u01(st)
        while p > L:
            k += 1
            p *= _u01(st)
        return float(k)
    u1 = max(_u01(st), 1e-12)
    u2 = _u01(st)
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return max(0.0, np.floor(lam + np.sqrt(lam) * z + 0.5))


@njit(parallel=True, cache=True)
def _kernel(N, sess, cond, actions, stream, stream_len, cqi_ser, cqi_len, se_tab,
            B, ov, dt, T, burn, pkt, buf, d0, seed, reps):
    S = N.shape[0]
    lat = np.zeros((S, 5, reps)); loss = np.zeros((S, 5, reps)); thr = np.zeros((S, 5, reps)); off = np.zeros((S, reps))
    sps = int(round(1.0 / dt))
    nsec = T // sps + 1                      # seconds of trace needed per run; windows never wrap around
    for s in prange(S):
        n = N[s]
        for r in range(reps):
            st = np.empty(1, np.uint64)
            z = np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(s) * np.uint64(0xBF58476D1CE4E5B9) \
                + np.uint64(r + 1) * np.uint64(0x94D049BB133111EB) + np.uint64(88172645463325252)
            st[0] = z if z != np.uint64(0) else np.uint64(88172645463325252)
            for _ in range(8):
                _u01(st)
            off_t = np.empty(n, np.int64); off_c = np.empty(n, np.int64)
            for i in range(n):
                off_t[i] = int(_u01(st) * (stream_len[sess[s, i]] - nsec))
                off_c[i] = int(_u01(st) * (cqi_len[cond[s, i]] - nsec))
            q = np.zeros((5, n)); sum_q = np.zeros(5); served = np.zeros(5); dropped = np.zeros(5)
            arrived = 0.0
            arr = np.empty(n); se = np.empty(n)
            for t in range(T):
                sec = t // sps
                for i in range(n):
                    sidx = sess[s, i]
                    rate = stream[sidx, off_t[i] + sec]
                    arr[i] = _poisson(rate * dt / pkt, st) * pkt
                    se[i] = se_tab[cqi_ser[cond[s, i], off_c[i] + sec]]
                if t >= burn:
                    for i in range(n):
                        arrived += arr[i]
                for a in range(5):
                    res_tot = actions[a] * B * ov * dt
                    for i in range(n):
                        q[a, i] += arr[i]
                    nact = 0
                    for i in range(n):
                        if q[a, i] > 0.0:
                            nact += 1
                    srv = 0.0
                    if nact > 0:
                        share = res_tot / nact
                        used = 0.0
                        for i in range(n):
                            if q[a, i] > 0.0 and se[i] > 0.0:
                                sv = min(q[a, i], share * se[i])
                                q[a, i] -= sv; used += sv / se[i]; srv += sv
                        rem = res_tot - used
                        n2 = 0
                        for i in range(n):
                            if q[a, i] > 1e-6 and se[i] > 0.0:
                                n2 += 1
                        if n2 > 0 and rem > 0.0:
                            share2 = rem / n2
                            for i in range(n):
                                if q[a, i] > 1e-6 and se[i] > 0.0:
                                    sv = min(q[a, i], share2 * se[i])
                                    q[a, i] -= sv; srv += sv
                    drop = 0.0; qs = 0.0
                    for i in range(n):
                        if q[a, i] > buf:
                            drop += q[a, i] - buf; q[a, i] = buf
                        qs += q[a, i]
                    if t >= burn:
                        sum_q[a] += qs; served[a] += srv; dropped[a] += drop
            dur = (T - burn) * dt
            for a in range(5):
                lat[s, a, r] = d0 + 1e3 * (sum_q[a] * dt) / max(served[a], 1.0)
                loss[s, a, r] = dropped[a] / max(arrived, 1.0)
                thr[s, a, r] = served[a] / dur
            off[s, r] = arrived / dur
    return lat, loss, thr, off


def simulate(state, seed, reps=1):
    """Run the scheduler for every state and every action.
    Returns latency_ms, loss (0-1), throughput_bps, offered_bps; shapes (n,5,reps) / (n,reps)."""
    return _kernel(state["N"].astype(np.int64), state["sess"].astype(np.int64), state["cond"].astype(np.int64),
                   ACTIONS, STREAM, STREAM_LEN, CQI_SER, CQI_LEN, CQI_SE,
                   P["B_TOTAL"], P["OVERHEAD"], P["DT"], P["T_STEPS"], P["BURN_STEPS"],
                   float(P["PKT_BITS"]), float(P["BUF_BITS"]), P["D0_MS"], int(seed), int(reps))


def qos_ok(lat, loss):
    return (lat <= P["D_MAX_MS"]) & (loss <= P["P_MAX"])


# ------------------------------------------------------------------ data generation
def generate_states(n, n_lo, n_hi, rng, stream_pool=None, cqi_pool=None):
    """Network states: N users; each user replays a randomly chosen measured streaming segment and follows
    its own randomly chosen measured CQI segment. stream_pool / cqi_pool restrict the segments that may be used
    (used for the held-out-session test)."""
    stream_pool = np.arange(len(STREAM_LEN)) if stream_pool is None else np.asarray(stream_pool)
    cqi_pool = np.arange(len(CQI_LEN)) if cqi_pool is None else np.asarray(cqi_pool)
    N = rng.integers(n_lo, n_hi + 1, n)
    sess = stream_pool[rng.integers(0, len(stream_pool), (n, n_hi))]
    cond = cqi_pool[rng.integers(0, len(cqi_pool), (n, n_hi))]
    mask = np.arange(n_hi)[None, :] < N[:, None]
    L = (STREAM_MEAN[sess] * mask).sum(1)
    cqi = (COND_MEAN_CQI[cond] * mask).sum(1) / N
    return dict(N=N, sess=sess, cond=cond, L=L, cqi=cqi)


def split_sessions(rng, frac_train=0.7):
    """Random split of the measured streaming and CQI segments into training and held-out pools."""
    out = {}
    for key, n in (("stream", len(STREAM_LEN)), ("cqi", len(CQI_LEN))):
        p = rng.permutation(n); k = int(frac_train * n)
        out[key] = (np.sort(p[:k]), np.sort(p[k:]))
    return out


def observe(state, rng, sig_l=None, sig_c=None):
    """Measurements the controller sees: noisy load and noisy mean CQI of the users."""
    sig_l = P["SIG_MEAS_L"] if sig_l is None else sig_l
    sig_c = P["SIG_MEAS_C"] if sig_c is None else sig_c
    n = len(state["N"])
    L_hat = state["L"] * np.exp(rng.normal(0, sig_l, n))
    c_hat = np.clip(state["cqi"] + rng.normal(0, sig_c, n), 1.0, 15.0)
    C5 = capacity(1.0, c_hat)
    return dict(N=state["N"].astype(float), L_mbps=L_hat / 1e6, cqi_mean=c_hat, C5_mbps=C5 / 1e6, rho5=L_hat / C5)


FEATURES_ALL = ["N", "L_mbps", "cqi_mean", "C5_mbps"]


def feature_matrix(obs, names):
    return np.column_stack([obs[k] for k in names])


def evaluate(state, rng):
    """One fresh realisation of traffic and link for every action (shared by all methods)."""
    lat, loss, thr, off = simulate(state, rng.integers(1, 2 ** 31 - 1), reps=1)
    lat, loss, thr = lat[:, :, 0], loss[:, :, 0], thr[:, :, 0]
    return lat, loss, thr, qos_ok(lat, loss)


def oracle_labels(state, rng):
    """Best action from the TRUE state: smallest action meeting QoS in at least P_SAT of REPS
    realisations; A5 if none does (infeasible)."""
    lat, loss, thr, off = simulate(state, rng.integers(1, 2 ** 31 - 1), reps=P["REPS"])
    ok = qos_ok(lat, loss)
    p_ok = ok.mean(2)
    meets = p_ok >= P["P_SAT"] - 1e-9
    label = np.where(meets.any(1), meets.argmax(1), 4)
    return dict(label=label, feasible=meets.any(1), p_ok=p_ok)
