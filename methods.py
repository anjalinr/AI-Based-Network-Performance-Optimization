"""Classical rules and ML models. Every method maps measured features -> action index 0..4."""
import time
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
import sim

ACT = sim.ACTIONS


def fast_macro_f1(y, p, k=5):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean()


# ------------------------------------------------------------------ classical rules
class RuleFixed:
    """Baseline 1: illustrative fixed thresholds on offered load (load-only).
    Thresholds are 20/40/60/80 % of a NOMINAL full-carrier capacity (SINR 15 dB)."""
    name = "Rule: fixed thresholds"
    tuned = False

    def __init__(self):
        c_nom = sim.P["B_TOTAL"] * sim.P["ETA"] * sim.spectral_eff(15.0) / 1e6
        self.thr = np.array([0.2, 0.4, 0.6, 0.8]) * c_nom
        self.c_nom = c_nom

    def fit(self, *a, **k):
        return self

    def predict(self, obs):
        return np.searchsorted(self.thr, obs["L_mbps"], side="left")


class RuleTuned(RuleFixed):
    """Baseline 2: same load-only rule, but the 4 thresholds are tuned on the training
    labels (coordinate descent, maximising macro-F1) - a fair 'best load-only rule'."""
    name = "Rule: tuned thresholds"
    tuned = True

    def fit(self, obs_tr, y_tr, *a, **k):
        L = obs_tr["L_mbps"]
        cand = np.quantile(L, np.linspace(0.005, 0.995, 200))
        thr = RuleFixed().thr.copy()
        best = fast_macro_f1(y_tr, np.searchsorted(thr, L))
        for _ in range(4):
            for j in range(4):
                lo = thr[j - 1] if j > 0 else -np.inf
                hi = thr[j + 1] if j < 3 else np.inf
                for c in cand[(cand > lo) & (cand < hi)]:
                    t2 = thr.copy(); t2[j] = c
                    f = fast_macro_f1(y_tr, np.searchsorted(t2, L))
                    if f > best:
                        best, thr = f, t2
        self.thr = thr
        return self


class RuleCapacity:
    """Baseline 3: capacity-aware rule. Smallest a with  L_hat <= theta * a * C5_hat
    (uses measured SINR and user count through C5_hat). theta tuned on training labels."""
    name = "Rule: capacity-aware"
    tuned = True

    def __init__(self, theta=0.8):
        self.theta = theta

    def fit(self, obs_tr, y_tr, *a, **k):
        best, th_best = -1, self.theta
        for th in np.arange(0.40, 1.21, 0.01):
            f = fast_macro_f1(y_tr, self._pred(obs_tr, th))
            if f > best:
                best, th_best = f, th
        self.theta = th_best
        return self

    @staticmethod
    def _pred(obs, th):
        k = np.searchsorted(ACT, obs["rho5"] / th, side="left")
        return np.minimum(k, 4)

    def predict(self, obs):
        return self._pred(obs, self.theta)


class Static:
    def __init__(self, idx, name):
        self.idx, self.name, self.tuned = idx, name, False

    def fit(self, *a, **k):
        return self

    def predict(self, obs):
        return np.full(len(obs["N"]), self.idx)


# ------------------------------------------------------------------ ML models
def _grid_dt():
    for d in [3, 4, 5, 6, 8, 10, 12, 16]:
        for leaf in [50, 20, 5, 1]:
            yield dict(max_depth=d, min_samples_leaf=leaf)


def _grid_rf():
    for d in [8, 12, 16]:
        for leaf in [20, 5, 1]:
            yield dict(n_estimators=100, max_depth=d, min_samples_leaf=leaf)


def _grid_mlp():
    for h in [(32,), (64, 32)]:
        for al in [1e-4, 1e-2]:
            yield dict(hidden_layer_sizes=h, alpha=al)


class SkClassifier:
    def __init__(self, name, feats, kind, seed=0):
        self.name, self.feats, self.kind, self.seed = name, feats, kind, seed
        self.tuned = True
        self.scaler = None
        self.model = None
        self.best_params = None
        self.val_f1 = None
        self.fit_seconds = None

    def _make(self, params):
        if self.kind == "dt":
            return DecisionTreeClassifier(random_state=self.seed, **params)
        if self.kind == "rf":
            return RandomForestClassifier(random_state=self.seed, n_jobs=2, **params)
        return MLPClassifier(max_iter=300, early_stopping=True, n_iter_no_change=15,
                             random_state=self.seed, **params)

    def _X(self, obs, fit=False):
        X = sim.feature_matrix(obs, self.feats)
        if self.kind == "mlp":
            if fit:
                self.scaler = StandardScaler().fit(X)
            X = self.scaler.transform(X)
        return X

    def fit(self, obs_tr, y_tr, obs_va, y_va):
        t0 = time.perf_counter()
        Xtr = self._X(obs_tr, fit=True)
        Xva = self._X(obs_va)
        grid = {"dt": _grid_dt, "rf": _grid_rf, "mlp": _grid_mlp}[self.kind]()
        best = -1
        for params in grid:                      # ordered simple -> complex
            m = self._make(params).fit(Xtr, y_tr)
            f1 = f1_score(y_va, m.predict(Xva), average="macro", labels=range(5), zero_division=0)
            if f1 > best + 1e-3:                 # prefer the simpler model on ties
                best, self.model, self.best_params = f1, m, params
        self.val_f1 = best
        self.fit_seconds = time.perf_counter() - t0
        return self

    def predict(self, obs):
        return self.model.predict(self._X(obs)).astype(int)


def build_methods(seed):
    return [
        Static(4, "Static A5 (100%)"),
        Static(2, "Static A3 (60%)"),
        RuleFixed(), RuleTuned(), RuleCapacity(),
        SkClassifier("DT (raw features)", sim.FEATURES_ALL, "dt", seed),
        SkClassifier("DT (normalised)", sim.FEATURES_NORM, "dt", seed),
        SkClassifier("DT (load-only)", sim.FEATURES_LOAD, "dt", seed),
        SkClassifier("RF (raw features)", sim.FEATURES_ALL, "rf", seed),
        SkClassifier("RF (normalised)", sim.FEATURES_NORM, "rf", seed),
        SkClassifier("MLP (raw features)", sim.FEATURES_ALL, "mlp", seed),
    ]
