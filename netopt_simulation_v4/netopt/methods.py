"""Classical rules and the Decision Tree model. Every method maps measured features -> action index 0..4
(0 = A1 = 20 %, ..., 4 = A5 = 100 % of the carrier)."""
import time
import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
import sim

ACT = sim.ACTIONS


def fast_macro_f1(y, p, k=5):
    cm = np.bincount(y * k + p, minlength=k * k).reshape(k, k)
    tp = np.diag(cm).astype(float)
    denom = 2 * tp + (cm.sum(0) - tp) + (cm.sum(1) - tp)
    return np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0).mean()


class RuleFixed:
    """Classical baseline 1: fixed thresholds on the offered load only.
    Thresholds are 20/40/60/80 % of a nominal full-carrier capacity (at CQI 11)."""
    name = "Fixed-threshold rule"

    def __init__(self):
        c_nom = sim.capacity(1.0, sim.P["NOMINAL_CQI"]) / 1e6
        self.thr = np.array([0.2, 0.4, 0.6, 0.8]) * c_nom

    def fit(self, *a, **k):
        return self

    def predict(self, obs):
        return np.searchsorted(self.thr, obs["L_mbps"], side="left")


class RuleCapacity:
    """Classical baseline 2: capacity-aware rule. Choose the smallest share a with
    L_hat <= theta * a * C5_hat, using the measured load and the measured link quality (through C5_hat).
    theta is tuned on the training labels."""
    name = "Capacity-aware rule"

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
        return np.minimum(np.searchsorted(ACT, obs["rho5"] / th, side="left"), 4)

    def predict(self, obs):
        return self._pred(obs, self.theta)


class DecisionTreeModel:
    """ML model: Decision Tree classifier. Hyper-parameters (max_depth, min_samples_leaf) are chosen on the
    validation set by macro-F1; the simpler tree is preferred when scores are equal."""
    name = "Decision Tree"

    def __init__(self, feats=None, seed=0):
        self.feats = feats or sim.FEATURES_ALL
        self.seed = seed

    @staticmethod
    def grid():
        for d in [3, 4, 5, 6, 8, 10, 12, 16]:
            for leaf in [50, 20, 5, 1]:
                yield dict(max_depth=d, min_samples_leaf=leaf)

    def fit(self, obs_tr, y_tr, obs_va, y_va):
        t0 = time.perf_counter()
        Xtr, Xva = sim.feature_matrix(obs_tr, self.feats), sim.feature_matrix(obs_va, self.feats)
        best, self.search = -1, []
        for params in self.grid():
            m = DecisionTreeClassifier(random_state=self.seed, **params).fit(Xtr, y_tr)
            f1 = f1_score(y_va, m.predict(Xva), average="macro", labels=range(5), zero_division=0)
            self.search.append(dict(params, val_macro_f1=f1))
            if f1 > best + 1e-3:
                best, self.model, self.best_params = f1, m, params
        self.val_f1, self.fit_seconds = best, time.perf_counter() - t0
        return self

    def predict(self, obs):
        return self.model.predict(sim.feature_matrix(obs, self.feats)).astype(int)
