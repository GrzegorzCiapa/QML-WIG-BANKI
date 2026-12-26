"""
Design choices of the exploration phase (Models 1-5), re-evaluated under one protocol (Section 7.3.10, Table 10).

1. Forecasting. Noiseless features of seven circuits (no entangling layer; star and ring layers with L = 1, 2, 3)
   and alternative classifiers on the features of the star circuit. Every variant is scored with the validation
   protocol (52-week walk-forward windows, in-window standardization) on the selection period (313 test weeks) and on
   the validation period (146 test weeks), with uniform and with optimized angular weights. Intervals: 95%
   moving-block bootstrap (b = 12 weeks, 10,000 resamples).
2. Hardware. Share of the analytical signal that the Odra 5 measurements retain: slope of the pooled regression of
   the measured on the analytical expectation values, for the circuits that were executed on the device.

Input:   data/dataset_final.csv, data/split_config.json, data/qpu_phi_*.csv
Output:  wyniki_recenzja/table_design_choices.csv, wyniki_recenzja/table_hardware_amplitude.csv
Run:     python design_choices.py   (about 3 minutes on 4 CPU cores)
"""
import glob
import json
import os
import warnings

os.environ.setdefault("PYTHONWARNINGS", "ignore")   # also silences the worker processes

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "wyniki_recenzja")
W = 52                      # rolling window (weeks)
N = 5                       # qubits
HUB = 3
SEED = 42
FINAL_MAP = ["pbv_pko", "zmiennosc", "pbv_peo", "rentownosc_10y", "pbv_san", "wig20",
             "pbv_ing", "wibor_3m", "pbv_mbk", "eurpln"]                       # Ry, Rz of q0, q1, ...
EARLY_MAP = ["pbv_pko", "wibor_3m", "pbv_peo", "rentownosc_10y", "pbv_san", "eurpln",
             "pbv_ing", "wig20", "pbv_mbk", "zmiennosc"]                       # pairing used in the exploration phase
OPT_W = np.array([0.10, 0.88, 0.26, 1.00, 0.98])
# native CZ gates on the Odra 5 star coupling map (Qiskit 2.x transpiler, basis r + cz, optimization level 3)
CZ = {("none", 1): 0, ("star", 1): 4, ("star", 2): 8, ("star", 3): 12, ("ring", 1): 11, ("ring", 2): 22, ("ring", 3): 36}


# ------------------------------------------------------------------ circuits
def causal_angles(x):
    """Min-max scaling to [0, 2 pi] with the preceding 52 weeks, clipped (same as in revision_analyses.py)."""
    out = []
    for t in range(W, len(x)):
        past = x[t - W:t]
        lo, hi = past.min(0), past.max(0)
        rng = np.where(hi - lo == 0, 1e-8, hi - lo)
        out.append(np.clip((x[t] - lo) / rng * 2 * np.pi, 0, 2 * np.pi))
    return np.array(out)


def cnots(layout, hub):
    if layout == "none":
        return []
    if layout == "star":
        return [(hub, k) for k in range(N) if k != hub]
    return [(i, (i + 1) % N) for i in range(N)]                                # ring 0-1-2-3-4-0


def features(ang, layout="star", layers=1, hub=HUB):
    """Exact <X_0..4>, <Y_0..4>, <Z_0..4> after `layers` blocks of Ry(ang[2q]) Rz(ang[2q+1]) and CNOTs."""
    idx = np.arange(2 ** N)
    state = np.zeros((len(ang), 2 ** N), complex)
    state[:, 0] = 1.0
    for _ in range(layers):
        for q in range(N):
            i0 = idx[(idx >> q) & 1 == 0]
            i1 = i0 | (1 << q)
            c, s = np.cos(ang[:, 2 * q] / 2)[:, None], np.sin(ang[:, 2 * q] / 2)[:, None]
            ph = np.exp(0.5j * ang[:, 2 * q + 1])[:, None]
            a, b = state[:, i0].copy(), state[:, i1].copy()
            state[:, i0], state[:, i1] = (c * a - s * b) / ph, (s * a + c * b) * ph
        for ctrl, targ in cnots(layout, hub):
            state = state[:, np.where((idx >> ctrl) & 1 == 1, idx ^ (1 << targ), idx)]
    out = np.zeros((len(ang), 3 * N))
    prob = np.abs(state) ** 2
    for q in range(N):
        i0 = idx[(idx >> q) & 1 == 0]
        i1 = i0 | (1 << q)
        coh = (state[:, i0].conj() * state[:, i1]).sum(1)
        out[:, q], out[:, N + q], out[:, 2 * N + q] = 2 * coh.real, 2 * coh.imag, prob[:, i0].sum(1) - prob[:, i1].sum(1)
    # values that are zero up to rounding errors are set to zero, so that the in-window standardization
    # does not amplify them (e.g. <Y> of the hub while WIBOR 3M is constant)
    return np.round(out, 12) + 0.0


def spherical(feats):
    """Radius, polar and azimuthal angle of every single-qubit Bloch vector (Model 5)."""
    x, y, z = feats[:, :N], feats[:, N:2 * N], feats[:, 2 * N:]
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    return np.hstack([r, np.arccos(np.clip(z / (r + 1e-8), -1, 1)), np.arctan2(y, x)])


# ------------------------------------------------------------------ classifiers
def svm(c=5.0, gamma="scale"):
    return lambda: SVC(kernel="rbf", C=c, gamma=gamma)


def tuned_svm(xtr, ytr):
    """C and gamma re-selected in every window by a three-fold time-series split (Model 2)."""
    folds, best = list(TimeSeriesSplit(n_splits=3).split(xtr)), (-1.0, None)
    for c in (0.1, 1.0, 5.0, 10.0, 50.0):
        for g in ("scale", 0.01, 0.1, 1.0):
            auc = []
            for tr, te in folds:
                if len(np.unique(ytr[tr])) < 2 or len(np.unique(ytr[te])) < 2:
                    continue
                m = SVC(kernel="rbf", C=c, gamma=g).fit(xtr[tr], ytr[tr])
                auc.append(roc_auc_score(ytr[te], m.decision_function(xtr[te])))
            if auc and np.mean(auc) > best[0]:
                best = (np.mean(auc), (c, g))
    c, g = best[1] or (5.0, "scale")
    return SVC(kernel="rbf", C=c, gamma=g).fit(xtr, ytr)


CLASSIFIERS = {
    "SVM, C = 0.5": svm(0.5), "SVM, C = 1": svm(1.0), "SVM, C = 10": svm(10.0), "SVM, C = 50": svm(50.0),
    "SVM, C and gamma tuned in each window": "tuned",
    "Logistic regression (L2)": lambda: LogisticRegression(C=1.0, max_iter=5000),
    "Random forest": lambda: RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=5,
                                                    random_state=SEED, n_jobs=1),
    "XGBoost": lambda: XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                                     colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, n_jobs=1, verbosity=0),
}


def walk_forward(feats, y, make):
    """One-step-ahead scores with a rolling 52-week training window."""
    score = []
    for t in range(W, len(y)):
        sc = StandardScaler().fit(feats[t - W:t])
        xtr, ytr, xte = sc.transform(feats[t - W:t]), y[t - W:t], sc.transform(feats[t:t + 1])
        m = tuned_svm(xtr, ytr) if make == "tuned" else make().fit(xtr, ytr)
        score.append(m.decision_function(xte)[0] if hasattr(m, "decision_function") else m.predict_proba(xte)[0, 1])
    return np.array(score)


# ------------------------------------------------------------------ statistics
def auc_interval(y, score, b=12, n_boot=10000, seed=SEED):
    """AUC with a 95% moving-block bootstrap interval; resampled AUCs are computed from observation counts."""
    n = len(y)
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / b))
    pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
    d = score[pos][:, None] - score[neg][None, :]
    win = (d > 0) + 0.5 * (d == 0)
    vals = []
    for _ in range(n_boot):
        st = rng.integers(0, n - b + 1, k)
        cnt = np.bincount((st[:, None] + np.arange(b)).ravel()[:n], minlength=n)
        wp, wn = cnt[pos], cnt[neg]
        if wp.sum() and wn.sum():
            vals.append(wp @ win @ wn / (wp.sum() * wn.sum()))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return win.mean(), lo, hi


def score_variant(group, name, cz, weights, feats, y, val0, make):
    rows = []
    for period, sl in (("selection", slice(0, val0)), ("validation", slice(val0, None))):
        s = walk_forward(feats[sl], y[sl], make)
        auc, lo, hi = auc_interval(y[sl][W:], s)
        rows.append(dict(Group=group, Variant=name, CZ=cz, Weights=weights, Period=period, Weeks=len(s),
                         AUC=auc, AUC_lo=lo, AUC_hi=hi))
    return rows


def forecasting(df, split):
    ang = causal_angles(df[FINAL_MAP].values)
    y = df["target_y"].astype(int).values[W:]
    val0 = split - W
    jobs = []
    for wname, w in (("uniform", np.ones(N)), ("optimized", OPT_W)):
        a = ang * np.repeat(w, 2)
        for (layout, layers), cz in CZ.items():
            label = "No entangling layer (0-CZ)" if layout == "none" else f"{layout.capitalize()}, L = {layers}"
            jobs.append(("circuit", label, cz, wname, features(a, layout, layers), y, val0, svm()))
        star = features(a)
        for cname, make in CLASSIFIERS.items():
            jobs.append(("classifier", cname, 4, wname, star, y, val0, make))
        jobs.append(("classifier", "XGBoost, spherical coordinates", 4, wname, spherical(star), y, val0,
                     CLASSIFIERS["XGBoost"]))
    done = Parallel(n_jobs=-1)(delayed(score_variant)(*j) for j in jobs)
    return pd.DataFrame([r for rows in done for r in rows])


# ------------------------------------------------------------------ hardware
def amplitude(name, cz, measured, exact, n_boot=2000):
    """MAE, Pearson r and regression slope of measured on exact values, pooled over weeks and observables."""
    runs, weeks, _ = measured.shape

    def slope(wk):
        x, z = np.tile(exact[wk], (runs, 1, 1)).ravel(), measured[:, wk].ravel()
        return np.cov(x, z, bias=True)[0, 1] / x.var()

    rng = np.random.default_rng(SEED)
    boot = [slope(rng.integers(0, weeks, weeks)) for _ in range(n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    e = np.abs(measured - exact[None])
    return dict(Circuit=name, CZ=cz, Runs=runs, Weeks=weeks, MAE=e.mean(),
                PearsonR=np.corrcoef(np.tile(exact, (runs, 1, 1)).ravel(), measured.ravel())[0, 1],
                Slope=slope(np.arange(weeks)), Slope_lo=lo, Slope_hi=hi, MeanAbsExact=np.abs(exact).mean())


def load(pattern):
    files = sorted(glob.glob(os.path.join(DATA, pattern)))
    return np.stack([pd.read_csv(p, index_col=0).values for p in files])


def hardware(df, split):
    final = causal_angles(df[FINAL_MAP].values)[split - W:] * np.repeat(OPT_W, 2)
    early = causal_angles(df[EARLY_MAP].values)
    # the exploration run of the ring circuit used fixed bounds for the angle scaling
    lo = np.array([0.3, 1.0, 0.3, 1.0, 0.3, 3.5, 0.3, 1500, 0.3, 5.0])
    hi = np.array([3.0, 10.0, 3.0, 10.0, 3.0, 6.0, 3.0, 3000, 3.0, 100.0])
    fixed = np.clip(2 * np.pi * (df[EARLY_MAP].values - lo) / (hi - lo), 0, 2 * np.pi)
    rows = [amplitude("0-CZ, three settings (Dec 2026)", 0, load("qpu_phi_0CZ_run_*.csv"), features(final, "none")),
            amplitude("Star, 15 circuits (Sep 2026)", 4, load("qpu_phi_VALIDATION_run_*.csv"), features(final)),
            amplitude("Star, three settings (Dec 2026)", 4, load("qpu_phi_STAR3B_run_*.csv"), features(final))]
    for hub in (0, 1, 4):
        rows.append(amplitude(f"Star, exploration run, hub q{hub} (Sep 2026)", 4,
                              load(f"qpu_phi_exploration_star_hub{hub}.csv"), features(early, "star", 1, hub)))
    rows.append(amplitude("Ring, exploration run (Sep 2026)", 11, load("qpu_phi_exploration_ring.csv"),
                          features(fixed, "ring")))
    return pd.DataFrame(rows)


def main():
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(DATA, "split_config.json")) as f:
        split = json.load(f)["split_idx"]
    df = pd.read_csv(os.path.join(DATA, "dataset_final.csv"), index_col=0, parse_dates=True)
    hw = hardware(df, split)
    hw.to_csv(os.path.join(OUT, "table_hardware_amplitude.csv"), index=False)
    print(hw.round(4).to_string(index=False))
    tab = forecasting(df, split)
    tab.to_csv(os.path.join(OUT, "table_design_choices.csv"), index=False)
    print(tab.pivot_table(index=["Group", "Variant", "CZ"], columns=["Period", "Weights"], values="AUC", sort=False)
          .round(3).to_string())
    val = tab[tab.Period == "validation"]
    print(f"validation AUC {val.AUC.min():.3f}-{val.AUC.max():.3f}; "
          f"intervals without 0.5: {int(((val.AUC_lo > 0.5) | (val.AUC_hi < 0.5)).sum())} of {len(val)}")


if __name__ == "__main__":
    main()
