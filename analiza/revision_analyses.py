"""
Revision analyses for manuscript ai-4680325 (PQK on Odra 5).

Inputs (folder ./data): dataset_final.csv, benchmark_weekly.csv (weekly values of the synthetic
benchmark), the 10 QPU feature files of the main runs (qpu_phi_VALIDATION_run_*) and the
additional Odra 5 runs of December 2026 (qpu_phi_0CZ_run_*, qpu_phi_STAR3B_run_*).

Outputs (folder ./wyniki_recenzja):
  table_main.csv                 - Table 4 (baselines, 0-CZ, block-bootstrap CIs, PT test)
  table_qpu_per_run.csv          - per-run metrics of the 10 main hardware runs
  table_threshold.csv            - Table 5, threshold rules (accuracy / balanced acc. / Youden / zero)
  table_threshold_stability.csv  - spread of the selected threshold across windows
  table_economic.csv             - Table 6, long/cash and long/short backtests, 0 and 10 bp
  table_qubit_mae.csv            - Table 7, per-qubit and per-basis hardware error
  table_qubit_mae_sd.csv         - same, mean and SD across the 10 runs
  table_noise_decomp.csv         - shot noise vs systematic error
  table_shots.csv                - Table 8, shot-count sensitivity (exact subsampling)
  table_gcq.csv, table_gcq_per_window.csv - geometric difference g_CQ
  table_horizon4.csv             - four-week horizon
  table_odra_new*.csv, odra_new_reference.json - Table 9, additional Odra 5 runs
  table_baselines_tuned.csv, table_baseline_tuning_grid.csv - baselines tuned on the selection period
  table_weights.csv              - optimized vs uniform angular weights, validation and selection period
  summary.json, extra_reference.json - key numbers used in the manuscript
  fig_confusion, fig_roc_bands, fig_threshold_time, fig_equity, fig_shots, fig_gcq (.png/.pdf)

Run:  python revision_analyses.py   (about 25 min on 4 CPU cores; QUICK=1 for a fast check)
"""
import os, glob, json, re, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.linalg import sqrtm
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, roc_auc_score, f1_score, matthews_corrcoef,
                             balanced_accuracy_score, roc_curve)
from sklearn.metrics.pairwise import rbf_kernel
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "wyniki_recenzja")
os.makedirs(OUT, exist_ok=True)
QUICK = os.environ.get("QUICK", "0") == "1"
B_BOOT = 2000 if QUICK else 10000
SEED = 42

# ------------------------------------------------------------------ data
with open(os.path.join(DATA, "split_config.json")) as f:
    SPLIT_IDX = json.load(f)["split_idx"]
W = 52
FEATURES_MAP = ['pbv_pko', 'zmiennosc', 'pbv_peo', 'rentownosc_10y', 'pbv_san', 'wig20',
                'pbv_ing', 'wibor_3m', 'pbv_mbk', 'eurpln']
OPT_W = np.array([0.10, 0.88, 0.26, 1.00, 0.98])
HUB = 3

df = pd.read_csv(os.path.join(DATA, "dataset_final.csv"), index_col=0, parse_dates=True)
X_raw = df[FEATURES_MAP].values
y_raw = df["target_y"].astype(int).values

# synthetic benchmark, last value of each week ending on Friday (empty in the two weeks without a common session);
# built in big-bank_1 from the equal-weighted daily % changes of the five P/BV series (raw data not redistributed)
bench_w = pd.read_csv(os.path.join(DATA, "benchmark_weekly.csv"), index_col=0, parse_dates=True)["benchmark"]
fwd_ret_all = (bench_w.shift(-1) / bench_w - 1).reindex(df.index).values  # r_{t->t+1}
fwd4_all = (bench_w.shift(-4) / bench_w - 1).reindex(df.index).values

valid = np.arange(W, len(X_raw))
Xq = []
for t in valid:
    past = X_raw[t - W:t]
    mn, mx = past.min(0), past.max(0)
    rg = np.where(mx - mn == 0, 1e-8, mx - mn)
    Xq.append(np.clip((X_raw[t] - mn) / rg * 2 * np.pi, 0, 2 * np.pi))
Xq = np.array(Xq) * np.repeat(OPT_W, 2)
y_all = y_raw[valid]
val0 = int(np.argmax(valid >= SPLIT_IDX))
yv = y_all[val0:]
Xc = X_raw[valid][val0:]
rv = fwd_ret_all[valid][val0:]
r4v = fwd4_all[valid][val0:]
dates_v = df.index[valid][val0:]
NV = len(yv)
STEPS = np.arange(W, NV)


def drop_rounding_noise(feats):
    """Set values that are zero up to floating-point error (about 1e-16) to zero.

    Without this step the in-window standardization would amplify such noise when a feature is constant in a
    window (e.g. <Y> of the hub while WIBOR 3M does not change, which happens only in the selection period).
    """
    return np.round(feats, 12) + 0.0


def pauli_features(ang, entangle=True):
    by, az = ang[:, 0::2], ang[:, 1::2]
    a, b, c = np.sin(by) * np.cos(az), np.sin(by) * np.sin(az), np.cos(by)
    if not entangle:
        return drop_rounding_noise(np.hstack([a, b, c]))
    P = np.zeros((len(ang), 15))
    per = [q for q in range(5) if q != HUB]
    prodx = np.prod(a[:, per], axis=1)
    for q in range(5):
        if q == HUB:
            P[:, q], P[:, 5 + q], P[:, 10 + q] = a[:, q] * prodx, b[:, q] * prodx, c[:, q]
        else:
            P[:, q], P[:, 5 + q], P[:, 10 + q] = a[:, q], b[:, q] * c[:, HUB], c[:, q] * c[:, HUB]
    return drop_rounding_noise(P)


Phi_star = pauli_features(Xq)[val0:]
Phi_0cz = pauli_features(Xq, entangle=False)[val0:]
qfiles = sorted(glob.glob(os.path.join(DATA, "qpu_phi_VALIDATION_run_*_hub3_*.csv")),
                key=lambda p: int(re.search(r"run_(\d+)_", p).group(1)))
qfiles = [p for p in qfiles if "copy" not in p]
QPU = np.stack([pd.read_csv(p, index_col=0).values for p in qfiles])  # (10, 198, 15)
assert QPU.shape[1] == NV, (QPU.shape, NV)
SHOTS = 4000


# ------------------------------------------------------------------ models
def thr_select(score_tr, y_tr, rule, grid):
    if rule == "zero":
        return 0.0 if grid[0] < 0 else 0.5
    best, bt = -np.inf, grid[0]
    for th in grid:
        p = (score_tr > th).astype(int)
        if rule == "acc":
            v = accuracy_score(y_tr, p)
        elif rule == "bacc":
            v = balanced_accuracy_score(y_tr, p)
        elif rule == "youden":
            tpr = p[y_tr == 1].mean() if (y_tr == 1).any() else 0
            tnr = 1 - p[y_tr == 0].mean() if (y_tr == 0).any() else 0
            v = tpr + tnr - 1
        if v > best:
            best, bt = v, th
    return bt


SVM_GRID = np.arange(-1.0, 1.0, 0.05)
PROB_GRID = np.arange(0.05, 0.96, 0.01)


def walk_svm(F, rules=("acc",), labels=None, gap=0):
    """Authors' protocol: StandardScaler + RBF-SVC(C=5, gamma=scale), decision_function, threshold on train window."""
    labels = yv if labels is None else labels
    sc, preds = [], {r: [] for r in rules}
    for t in STEPS:
        lo, hi = t - W - gap, t - gap
        s = StandardScaler().fit(F[lo:hi])
        m = SVC(kernel="rbf", C=5.0, gamma="scale").fit(s.transform(F[lo:hi]), labels[lo:hi])
        dtr = m.decision_function(s.transform(F[lo:hi]))
        dte = m.decision_function(s.transform(F[t:t + 1]))[0]
        sc.append(dte)
        for r in rules:
            preds[r].append(int(dte > thr_select(dtr, labels[lo:hi], r, SVM_GRID)))
    return np.array(sc), {r: np.array(v) for r, v in preds.items()}


def exact_if_null(m, ytr, ptr, pte):
    """If a logistic model sets every coefficient exactly to zero, the exact minimiser predicts the
    base rate of the training window. Use that value instead of the solver's approximate intercept,
    so that ties between such windows are not broken by solver noise (relevant for strong L1 penalties)."""
    if hasattr(m, "coef_") and not np.any(m.coef_):
        return np.full(len(ytr), ytr.mean()), float(ytr.mean())
    return ptr, pte


def make_l1():
    try:
        return LogisticRegression(C=1.0, l1_ratio=1.0, solver="saga", max_iter=5000, random_state=SEED)
    except TypeError:
        return LogisticRegression(C=1.0, penalty="l1", solver="liblinear", random_state=SEED)


def walk_prob(make, F, rules=("acc",)):
    sc, preds = [], {r: [] for r in rules}
    for t in STEPS:
        s = StandardScaler().fit(F[t - W:t])
        Xtr, ytr = s.transform(F[t - W:t]), yv[t - W:t]
        m = make().fit(Xtr, ytr)
        ptr = m.predict_proba(Xtr)[:, 1]
        pte = m.predict_proba(s.transform(F[t:t + 1]))[0, 1]
        ptr, pte = exact_if_null(m, ytr, ptr, pte)
        sc.append(pte)
        for r in rules:
            preds[r].append(int(pte > thr_select(ptr, ytr, r, PROB_GRID)))
    return np.array(sc), {r: np.array(v) for r, v in preds.items()}


# ------------------------------------------------------------------ statistics
YT = yv[STEPS]
N = len(YT)


def mbb_indices(n, b, B, seed=SEED):
    rng = np.random.default_rng(seed)
    k = int(np.ceil(n / b))
    for _ in range(B):
        st = rng.integers(0, n - b + 1, k)
        yield np.concatenate([np.arange(s, s + b) for s in st])[:n]


def mbb_ci(fn, *arrs, b=12, B=B_BOOT, y=None):
    y = YT if y is None else y
    vals = []
    for idx in mbb_indices(len(y), b, B):
        if len(np.unique(y[idx])) < 2:
            continue
        vals.append(fn(y[idx], *[a[idx] for a in arrs]))
    return np.percentile(vals, [2.5, 97.5])


def pesaran_timmermann(y, p):
    """PT (1992) test of directional accuracy; returns statistic and one-sided p-value."""
    n = len(y)
    py, px = y.mean(), p.mean()
    phat = (y == p).mean()
    pstar = py * px + (1 - py) * (1 - px)
    vp = pstar * (1 - pstar) / n
    vs = ((2 * py - 1) ** 2 * px * (1 - px) / n + (2 * px - 1) ** 2 * py * (1 - py) / n
          + 4 * py * px * (1 - py) * (1 - px) / n ** 2)
    if vp - vs <= 0:
        return np.nan, np.nan
    st = (phat - pstar) / np.sqrt(vp - vs)
    return st, 1 - stats.norm.cdf(st)


def metrics_row(name, score, pred, y=None, ci=True):
    y = YT if y is None else y
    row = dict(Model=name, Accuracy=accuracy_score(y, pred), F1=f1_score(y, pred, zero_division=0),
               BalancedAcc=balanced_accuracy_score(y, pred), MCC=matthews_corrcoef(y, pred))
    row["AUC"] = roc_auc_score(y, score) if score is not None else 0.5
    if ci and score is not None:
        row["AUC_lo"], row["AUC_hi"] = mbb_ci(roc_auc_score, score, y=y)
    if ci and pred.std() > 0:
        row["BA_lo"], row["BA_hi"] = mbb_ci(balanced_accuracy_score, pred, y=y)
        row["MCC_lo"], row["MCC_hi"] = mbb_ci(matthews_corrcoef, pred, y=y)
    row["PT_stat"], row["PT_p"] = pesaran_timmermann(y, pred) if pred.std() > 0 else (np.nan, np.nan)
    return row


# ================================================================== 1. main table
print(">>> 1. Main comparison (models x walk-forward, 146 steps)")
RULES = ("acc", "bacc", "youden", "zero")
res = {}
res["Classical SVM"] = walk_svm(Xc, RULES)
res["Ideal PQK (star, 4 CZ)"] = walk_svm(Phi_star, RULES)
res["Ideal PQK (0-CZ, product)"] = walk_svm(Phi_0cz, RULES)
qpu_sc, qpu_pr = [], []
for r in range(QPU.shape[0]):
    s, p = walk_svm(QPU[r], RULES)
    qpu_sc.append(s); qpu_pr.append(p)
    print(f"    QPU run {r + 1} done")
qpu_sc = np.array(qpu_sc)
ens_sc = qpu_sc.mean(0)
print("    classical baselines")
res["Logistic regression (L2)"] = walk_prob(lambda: LogisticRegression(C=1.0, max_iter=2000), Xc, RULES)
res["Logistic regression (L1)"] = walk_prob(lambda: make_l1(), Xc, RULES)
res["Random forest"] = walk_prob(lambda: RandomForestClassifier(n_estimators=300, max_depth=3, min_samples_leaf=5,
                                                                random_state=SEED, n_jobs=-1), Xc, RULES)
res["XGBoost"] = walk_prob(lambda: XGBClassifier(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8,
                                                 colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                                                 n_jobs=2, verbosity=0), Xc, RULES)

# ensemble prediction = majority vote of the 10 runs (also report sign of mean decision score with acc-threshold)
vote = (np.mean([p["acc"] for p in qpu_pr], 0) > 0.5).astype(int)

rows = [metrics_row("Always Up (naive)", None, np.ones(N, int))]
order = ["Classical SVM", "Logistic regression (L2)", "Logistic regression (L1)", "Random forest", "XGBoost",
         "Ideal PQK (0-CZ, product)", "Ideal PQK (star, 4 CZ)"]
for k in order:
    rows.append(metrics_row(k, res[k][0], res[k][1]["acc"]))
per_run = pd.DataFrame([dict(Run=r + 1, AUC=roc_auc_score(YT, qpu_sc[r]),
                             Accuracy=accuracy_score(YT, qpu_pr[r]["acc"]),
                             F1=f1_score(YT, qpu_pr[r]["acc"]),
                             BalancedAcc=balanced_accuracy_score(YT, qpu_pr[r]["acc"]),
                             MCC=matthews_corrcoef(YT, qpu_pr[r]["acc"])) for r in range(len(qpu_sc))])
per_run.to_csv(os.path.join(OUT, "table_qpu_per_run.csv"), index=False)
rows.append(dict(Model="Odra 5 PQK (10 runs, mean)", **{c: per_run[c].mean() for c in per_run.columns if c != "Run"},
                 **{c + "_sd": per_run[c].std(ddof=0) for c in per_run.columns if c != "Run"}))
rows.append(metrics_row("Odra 5 PQK (ensemble, vote)", ens_sc, vote))
T = pd.DataFrame(rows)
T.to_csv(os.path.join(OUT, "table_main.csv"), index=False)
print(T[["Model", "Accuracy", "AUC", "AUC_lo", "AUC_hi", "F1", "BalancedAcc", "MCC", "PT_p"]].round(3).to_string())

# IID bootstrap for comparison with the previous manuscript version
def iid_ci(score, B=B_BOOT):
    rng = np.random.RandomState(SEED); v = []
    for _ in range(B):
        i = rng.randint(0, N, N)
        if len(np.unique(YT[i])) < 2: continue
        v.append(roc_auc_score(YT[i], score[i]))
    return np.percentile(v, [2.5, 97.5])

# ================================================================== 2. threshold rules
print(">>> 2. Threshold-rule sensitivity")
trow = []
for k in ["Classical SVM", "Ideal PQK (0-CZ, product)", "Ideal PQK (star, 4 CZ)", "Logistic regression (L2)",
          "Logistic regression (L1)", "Random forest", "XGBoost"]:
    for rule in RULES:
        p = res[k][1][rule]
        trow.append(dict(Model=k, Rule=rule, Accuracy=accuracy_score(YT, p), BalancedAcc=balanced_accuracy_score(YT, p),
                         MCC=matthews_corrcoef(YT, p), F1=f1_score(YT, p, zero_division=0), FracUp=p.mean()))
for rule in RULES:
    ps = [qpu_pr[r][rule] for r in range(len(qpu_pr))]
    trow.append(dict(Model="Odra 5 PQK (10-run mean)", Rule=rule,
                     Accuracy=np.mean([accuracy_score(YT, p) for p in ps]),
                     BalancedAcc=np.mean([balanced_accuracy_score(YT, p) for p in ps]),
                     MCC=np.mean([matthews_corrcoef(YT, p) for p in ps]),
                     F1=np.mean([f1_score(YT, p, zero_division=0) for p in ps]), FracUp=np.mean([p.mean() for p in ps])))
TT = pd.DataFrame(trow)
TT.to_csv(os.path.join(OUT, "table_threshold.csv"), index=False)
print(TT.round(3).to_string())

# ================================================================== 3. economic evaluation
print(">>> 3. Economic evaluation")
R = rv[STEPS]
R = np.nan_to_num(R)


def backtest(pos, cost_bp):
    pos = np.asarray(pos, float)
    turn = np.abs(np.diff(np.concatenate([[0.0], pos])))
    ret = pos * R - turn * cost_bp / 1e4
    wealth = np.cumprod(1 + ret)
    peak = np.maximum.accumulate(np.concatenate([[1.0], wealth]))[1:]
    mdd = (wealth / peak - 1).min()
    ann = wealth[-1] ** (52 / len(ret)) - 1
    sh = ret.mean() / ret.std(ddof=1) * np.sqrt(52) if ret.std() > 0 else np.nan
    return dict(CumReturn=wealth[-1] - 1, AnnReturn=ann, Sharpe=sh, MaxDD=mdd, Trades=int(turn.sum())), wealth


erow, curves = [], {}
strat = {"Buy & Hold (Always Up)": np.ones(N), "Classical SVM": res["Classical SVM"][1]["acc"],
         "Logistic regression (L2)": res["Logistic regression (L2)"][1]["acc"],
         "Logistic regression (L1)": res["Logistic regression (L1)"][1]["acc"],
         "Random forest": res["Random forest"][1]["acc"], "XGBoost": res["XGBoost"][1]["acc"],
         "Ideal PQK (0-CZ, product)": res["Ideal PQK (0-CZ, product)"][1]["acc"],
         "Ideal PQK (star, 4 CZ)": res["Ideal PQK (star, 4 CZ)"][1]["acc"],
         "Odra 5 PQK (ensemble, vote)": vote}
for name, p in strat.items():
    for mode in ["long/cash", "long/short"]:
        pos = p if mode == "long/cash" else 2 * p - 1
        if name.startswith("Buy") and mode == "long/short":
            continue
        for c in [0, 10]:
            m, wv = backtest(pos, c)
            erow.append(dict(Strategy=name, Mode=mode, Cost_bp=c, **m))
            if mode == "long/cash" and c == 10:
                curves[name] = wv
# mean over the single QPU runs (long/cash and long/short)
for mode in ["long/cash", "long/short"]:
    for c in [0, 10]:
        qe = [backtest(p["acc"] if mode == "long/cash" else 2 * p["acc"] - 1, c)[0] for p in qpu_pr]
        erow.append(dict(Strategy="Odra 5 PQK (10-run mean)", Mode=mode, Cost_bp=c,
                         **{k: np.mean([q[k] for q in qe]) for k in qe[0]}))
E = pd.DataFrame(erow)
E.to_csv(os.path.join(OUT, "table_economic.csv"), index=False)
print(E.round(3).to_string())

# ================================================================== 4. hardware characterisation
print(">>> 4. Hardware error per qubit / basis and noise decomposition")
ideal = Phi_star  # (198, 15)
diff = QPU - ideal[None]
basis = ["X", "Y", "Z"]
qrow = []
for b_i, b in enumerate(basis):
    for q in range(5):
        j = b_i * 5 + q
        qrow.append(dict(Qubit=f"q{q}" + (" (hub)" if q == HUB else ""), Basis=b,
                         MAE=np.abs(diff[:, :, j]).mean(), Bias=diff[:, :, j].mean(),
                         Pearson_r=stats.pearsonr(QPU[:, :, j].ravel(), np.tile(ideal[:, j], QPU.shape[0]))[0]
                         if ideal[:, j].std() > 1e-9 else np.nan,
                         MeanAbsIdeal=np.abs(ideal[:, j]).mean()))
Q = pd.DataFrame(qrow)
Q.to_csv(os.path.join(OUT, "table_qubit_mae.csv"), index=False)
per_q = Q.groupby("Qubit")["MAE"].mean()
print(Q.round(4).to_string()); print(per_q.round(4))
r_all = stats.pearsonr(QPU.ravel(), np.tile(ideal, (QPU.shape[0], 1, 1)).ravel())[0]
mae_all = np.abs(diff).mean()

# decomposition: shot-noise variance predicted from binomial statistics vs observed run-to-run variance
mean_q = QPU.mean(0)
shot_var = ((1 - mean_q ** 2) / SHOTS)                           # per element
obs_var = QPU.var(0, ddof=1)
sys_err = np.abs(mean_q - ideal)                                  # systematic (averaged over 10 runs)
shot_sd_mean = np.sqrt(shot_var / QPU.shape[0])                   # residual shot noise in 10-run mean
D = pd.DataFrame([dict(
    ShotNoiseSD_single_run=np.sqrt(shot_var).mean(),
    ObservedRunToRunSD=np.sqrt(obs_var).mean(),
    RatioObservedToShot=np.sqrt(obs_var.mean() / shot_var.mean()),
    SystematicMAE_10run_mean=sys_err.mean(),
    ResidualShotSD_10run_mean=shot_sd_mean.mean(),
    TotalMAE_single_run=mae_all)])
D.to_csv(os.path.join(OUT, "table_noise_decomp.csv"), index=False)
print(D.round(4).to_string())

# ================================================================== 5. shot-count sensitivity
print(">>> 5. Shot-count sensitivity (exact subsampling of the recorded 4000 shots)")
rng = np.random.default_rng(SEED)
S_LIST = [50, 100, 250, 500, 1000, 2000, 4000]
RUNS_FOR_SHOTS = list(range(QPU.shape[0])) if not QUICK else [0, 1]
srow = []
n_plus = np.rint((1 + QPU) / 2 * SHOTS).astype(int)  # number of +1 outcomes per observable
for S in S_LIST:
    aucs, maes = [], []
    for r in RUNS_FOR_SHOTS:
        if S == SHOTS:
            F = QPU[r]
        else:
            k = rng.hypergeometric(n_plus[r], SHOTS - n_plus[r], S)
            F = 2 * k / S - 1
        maes.append(np.abs(F - ideal).mean())
        s, _ = walk_svm(F, ("acc",))
        aucs.append(roc_auc_score(YT, s))
    srow.append(dict(Shots=S, MAE_mean=np.mean(maes), MAE_sd=np.std(maes), AUC_mean=np.mean(aucs),
                     AUC_sd=np.std(aucs), ShotNoiseSD_theory=np.sqrt((1 - ideal ** 2) / S).mean()))
    print(f"    S={S}: MAE={np.mean(maes):.4f}, AUC={np.mean(aucs):.3f}")
SS = pd.DataFrame(srow)
SS.to_csv(os.path.join(OUT, "table_shots.csv"), index=False)

# ================================================================== 6. geometric difference
print(">>> 6. Geometric difference g_CQ (Huang et al. 2021)")


def norm_k(K):
    return K * (K.shape[0] / np.trace(K))


def gcq(Kc, Kq, lam=1e-3):
    Kc, Kq = norm_k(Kc), norm_k(Kq)
    sq = np.real(sqrtm(Kq))
    M = sq @ np.linalg.inv(Kc + lam * np.eye(len(Kc))) @ sq
    return float(np.sqrt(np.max(np.abs(np.linalg.eigvalsh((M + M.T) / 2)))))


def kern(F):
    Z = StandardScaler().fit_transform(F)
    return rbf_kernel(Z, gamma=1.0 / (Z.shape[1] * Z.var()))


grow = []
for t in STEPS:
    Kc = kern(Xc[t - W:t])
    grow.append(dict(t=t, date=str(dates_v[t].date()),
                     g_star=gcq(Kc, kern(Phi_star[t - W:t])),
                     g_0cz=gcq(Kc, kern(Phi_0cz[t - W:t])),
                     g_qpu=gcq(Kc, kern(QPU[0][t - W:t])),
                     g_star_lam1e2=gcq(Kc, kern(Phi_star[t - W:t]), lam=1e-2),
                     **{f"g_qpu_run{r + 1}": gcq(Kc, kern(QPU[r][t - W:t])) for r in range(1, QPU.shape[0])}))
G = pd.DataFrame(grow)  # g_qpu = run 1 (the run shown in fig_gcq), g_qpu_run2, ... = the other runs
G.to_csv(os.path.join(OUT, "table_gcq_per_window.csv"), index=False)
Gs = G.drop(columns=["t", "date"]).describe(percentiles=[.25, .5, .75]).T
Gs.to_csv(os.path.join(OUT, "table_gcq.csv"))
print(Gs.round(3).to_string(), "\n    sqrt(N) =", np.sqrt(W))

# ================================================================== 7. 4-week horizon
print(">>> 7. Four-week horizon (labels I(P_{t+4} > P_t); last training sample is week t-5)")
y4 = (r4v > 0).astype(int)
ok = ~np.isnan(r4v)
GAP = 3  # training samples t-56, ..., t-5: the 4-week label of the last one is realised in week t-1
steps4 = STEPS[ok[STEPS] & (STEPS >= W + GAP + 1)]
h_rows = []
for name, F in [("Classical SVM", Xc), ("Ideal PQK (star, 4 CZ)", Phi_star), ("Ideal PQK (0-CZ, product)", Phi_0cz)] + \
               [(f"Odra 5 PQK (run {r + 1})", QPU[r]) for r in range(QPU.shape[0])]:
    sc, pr = [], []
    for t in steps4:
        lo, hi = t - W - GAP - 1, t - GAP - 1
        s = StandardScaler().fit(F[lo:hi])
        m = SVC(kernel="rbf", C=5.0, gamma="scale").fit(s.transform(F[lo:hi]), y4[lo:hi])
        dtr = m.decision_function(s.transform(F[lo:hi]))
        d = m.decision_function(s.transform(F[t:t + 1]))[0]
        sc.append(d); pr.append(int(d > thr_select(dtr, y4[lo:hi], "acc", SVM_GRID)))
    sc, pr = np.array(sc), np.array(pr)
    yy = y4[steps4]
    row = dict(Model=name, N=len(yy), UpShare=yy.mean(), Accuracy=accuracy_score(yy, pr), AUC=roc_auc_score(yy, sc),
               BalancedAcc=balanced_accuracy_score(yy, pr), MCC=matthews_corrcoef(yy, pr))
    row["AUC_lo"], row["AUC_hi"] = mbb_ci(roc_auc_score, sc, y=yy)
    h_rows.append(row)
H = pd.DataFrame(h_rows)
runs = H[H.Model.str.startswith("Odra 5")]
mets = ["Accuracy", "AUC", "BalancedAcc", "MCC"]
base = dict(N=len(yy), UpShare=yy.mean())
H = pd.concat([H, pd.DataFrame([dict(Model="Odra 5 PQK (mean of the runs)", **base, **runs[mets].mean()),
                                dict(Model="Odra 5 PQK (SD of the runs)", **base, **runs[mets].std(ddof=1))])], ignore_index=True)
H.to_csv(os.path.join(OUT, "table_horizon4.csv"), index=False)
print(H.round(3).to_string())


# ================================================================== 8. new Odra runs (revision experiments)
# odra_revision_runs.py --exp 0CZ / --exp STAR3B (3 runs each, 3 global-basis circuits per week, 4000 shots)
# -> qpu_phi_0CZ_run_*.csv / qpu_phi_STAR3B_run_*.csv copied into ./data
print(">>> 8. New Odra 5 runs: 0-CZ ablation and 3-basis readout")
new_rows, new_sum, new_q = [], [], []
NEW = {}
for exp, ideal_ref, label in [("0CZ", Phi_0cz, "Odra 5 PQK, 0-CZ"), ("STAR3B", Phi_star, "Odra 5 PQK, star, 3-basis readout")]:
    fs = sorted(glob.glob(os.path.join(DATA, f"qpu_phi_{exp}_run_*.csv")),
                key=lambda p: int(re.search(r"run_(\d+)", p).group(1)))
    if not fs:
        continue
    Fr = np.stack([pd.read_csv(f_, index_col=0).values for f_ in fs])
    assert Fr.shape[1:] == (NV, 15), Fr.shape
    sc_r, pr_r = [], []
    for k, F in enumerate(Fr):
        s_, p_ = walk_svm(F, ("acc",))
        sc_r.append(s_); pr_r.append(p_["acc"])
        r_ = dict(Experiment=exp, Run=k + 1, AUC=roc_auc_score(YT, s_), Accuracy=accuracy_score(YT, p_["acc"]),
                  F1=f1_score(YT, p_["acc"]),
                  BalancedAcc=balanced_accuracy_score(YT, p_["acc"]), MCC=matthews_corrcoef(YT, p_["acc"]),
                  FeatureMAE_vs_ideal=np.abs(F - ideal_ref).mean(),
                  Pearson_r_vs_ideal=stats.pearsonr(F.ravel(), ideal_ref.ravel())[0])
        if exp == "STAR3B":
            r_["FeatureMAE_vs_15circuit_mean"] = np.abs(F - QPU.mean(0)).mean()
            r_["Pearson_r_vs_15circuit_mean"] = stats.pearsonr(F.ravel(), QPU.mean(0).ravel())[0]
        new_rows.append(r_)
    sc_r, pr_r = np.array(sc_r), np.array(pr_r)
    vote_r = (pr_r.mean(0) > 0.5).astype(int)
    ens_r = sc_r.mean(0)
    NEW[exp] = dict(F=Fr, sc=sc_r, pr=pr_r, ens=ens_r, vote=vote_r)
    row = metrics_row(f"{label} (ensemble of {len(fs)} runs, vote)", ens_r, vote_r)
    row["Experiment"] = exp
    row["AUC_runs_mean"] = np.mean([roc_auc_score(YT, s_) for s_ in sc_r])
    row["AUC_runs_sd"] = np.std([roc_auc_score(YT, s_) for s_ in sc_r])
    row["Acc_runs_mean"] = np.mean([accuracy_score(YT, p_) for p_ in pr_r])
    row["Acc_runs_sd"] = np.std([accuracy_score(YT, p_) for p_ in pr_r])
    for nm_, fn_ in (("F1", f1_score), ("BA", balanced_accuracy_score), ("MCC", matthews_corrcoef)):
        v_ = [fn_(YT, p_) for p_ in pr_r]
        row[nm_ + "_runs_mean"], row[nm_ + "_runs_sd"] = np.mean(v_), np.std(v_)
    row["FeatureMAE_vs_ideal"] = np.abs(Fr - ideal_ref[None]).mean()
    row["RunToRun_SD"] = Fr.std(0, ddof=1).mean()
    new_sum.append(row)
    for q in range(5):
        cols = [q, 5 + q, 10 + q]
        new_q.append(dict(Experiment=exp, Qubit=f"q{q}" + (" (hub)" if q == HUB else ""),
                          MAE=np.abs(Fr[:, :, cols] - ideal_ref[None][:, :, cols]).mean()))

if NEW:
    NR = pd.DataFrame(new_rows); NR.to_csv(os.path.join(OUT, "table_odra_new.csv"), index=False)
    NS = pd.DataFrame(new_sum); NS.to_csv(os.path.join(OUT, "table_odra_new_summary.csv"), index=False)
    NQ = pd.DataFrame(new_q).pivot(index="Qubit", columns="Experiment", values="MAE")
    NQ["STAR_15circuit"] = Q.groupby("Qubit")["MAE"].mean()
    NQ.to_csv(os.path.join(OUT, "table_odra_new_qubit_mae.csv"))
    print(NR.round(4).to_string()); print(NS.round(4).to_string()); print(NQ.round(4).to_string())
    # reference values for the original 15-circuit star runs
    ref = dict(RunToRun_SD_15circuit=QPU.std(0, ddof=1).mean(),
               FeatureMAE_15circuit=np.abs(QPU - Phi_star[None]).mean(),
               PairwiseMAE_15circuit_runs=np.mean([np.abs(QPU[i] - QPU[j]).mean()
                                                   for i in range(len(QPU)) for j in range(i + 1, len(QPU))]))
    # paired moving-block bootstrap of the AUC difference between hardware ensembles
    def d_auc(y, a, b):
        return roc_auc_score(y, a) - roc_auc_score(y, b)
    if "0CZ" in NEW:
        ref["dAUC_star10_minus_0CZ"] = d_auc(YT, ens_sc, NEW["0CZ"]["ens"])
        ref["dAUC_star10_minus_0CZ_CI"] = mbb_ci(d_auc, ens_sc, NEW["0CZ"]["ens"]).tolist()
        ref["dAUC_ideal_star_minus_ideal_0CZ"] = d_auc(YT, res["Ideal PQK (star, 4 CZ)"][0], res["Ideal PQK (0-CZ, product)"][0])
        # agreement of weekly predictions star (vote of 10) vs 0-CZ (vote of 3)
        ref["vote_agreement_star_vs_0CZ"] = float((vote == NEW["0CZ"]["vote"]).mean())
        ref["FeatureMAE_0CZ_vs_ideal_star"] = float(np.abs(NEW["0CZ"]["F"] - Phi_star[None]).mean())
    if "STAR3B" in NEW:
        ref["dAUC_star10_minus_STAR3B"] = d_auc(YT, ens_sc, NEW["STAR3B"]["ens"])
        ref["dAUC_star10_minus_STAR3B_CI"] = mbb_ci(d_auc, ens_sc, NEW["STAR3B"]["ens"]).tolist()
        ref["vote_agreement_star_vs_STAR3B"] = float((vote == NEW["STAR3B"]["vote"]).mean())
    ref = {k: (float(v) if np.isscalar(v) else v) for k, v in ref.items()}
    with open(os.path.join(OUT, "odra_new_reference.json"), "w") as f:
        json.dump(ref, f, indent=1)
    print(json.dumps(ref, indent=1))
else:
    print(">>> 8. no new Odra files found in data/ (expected before the authors' QPU runs)")

# ================================================================== figures
print(">>> Figures")
plt.rcParams.update({"font.family": "serif", "font.size": 10})
FPR = np.linspace(0, 1, 101)


def roc_band(score, B=1000 if not QUICK else 300):
    tprs = []
    for idx in mbb_indices(N, 12, B):
        if len(np.unique(YT[idx])) < 2: continue
        f, t_, _ = roc_curve(YT[idx], score[idx]); tprs.append(np.interp(FPR, f, t_))
    return np.percentile(tprs, [2.5, 97.5], axis=0)


panels = [("Classical SVM", res["Classical SVM"][0], "#2ca02c"),
          ("Ideal PQK (analytical)", res["Ideal PQK (star, 4 CZ)"][0], "#1f77b4"),
          ("Odra 5 PQK (ensemble)", ens_sc, "#9467bd")]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True)
for ax, (nm, s, col) in zip(axs, panels):
    f, t_, _ = roc_curve(YT, s)
    lo, hi = roc_band(s)
    ax.fill_between(FPR, lo, hi, color=col, alpha=0.2, label="95% band (MBB, b=12)")
    ax.plot(f, t_, color=col, lw=1.8, label=f"AUC = {roc_auc_score(YT, s):.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_title(nm); ax.set_xlabel("False positive rate"); ax.grid(alpha=0.3); ax.legend(loc="lower right", fontsize=8)
axs[0].set_ylabel("True positive rate")
plt.tight_layout()
for e in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_roc_bands.{e}"), dpi=300)
plt.close()

fig, ax1 = plt.subplots(figsize=(5.5, 3.6))
ax1.errorbar(SS.Shots, SS.MAE_mean, yerr=SS.MAE_sd, marker="o", color="#d62728", label="MAE vs analytical")
ax1.plot(SS.Shots, SS.ShotNoiseSD_theory, ":", color="#d62728", label="shot-noise SD (theory)")
ax1.set_xscale("log"); ax1.set_xlabel("Shots per observable S"); ax1.set_ylabel("Feature error", color="#d62728")
ax2 = ax1.twinx()
ax2.errorbar(SS.Shots, SS.AUC_mean, yerr=SS.AUC_sd, marker="s", color="#9467bd", label="AUC (mean over runs)")
ax2.axhline(0.5, color="gray", ls="--", lw=0.8); ax2.set_ylabel("Out-of-sample AUC", color="#9467bd")
h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="upper right"); ax1.grid(alpha=0.3)
plt.tight_layout()
for e in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_shots.{e}"), dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6.5, 3.4))
gd = pd.to_datetime(G.date)
ax.plot(gd, G.g_star, label="Ideal PQK (star)", color="#1f77b4")
ax.plot(gd, G.g_qpu, label="Odra 5 PQK (run 1)", color="#9467bd", alpha=0.8)
ax.plot(gd, G.g_0cz, label="Ideal PQK (0-CZ)", color="#ff7f0e", ls="--")
ax.axhline(np.sqrt(W), color="gray", ls=":", label=r"$\sqrt{M}$ (M = 52)")
ax.set_ylabel(r"$g_{CQ}$"); ax.set_xlabel("End of training window"); ax.grid(alpha=0.3)
ax.set_ylim(top=1.25 * max(G.g_star.max(), G.g_qpu.max(), G.g_0cz.max())); ax.legend(fontsize=8, ncol=2, loc="upper center")
plt.tight_layout()
for e in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_gcq.{e}"), dpi=300)
plt.close()

fig, ax = plt.subplots(figsize=(6.5, 3.6))
for nm, wv in curves.items():
    ax.plot(dates_v[STEPS], wv, label=nm, lw=1.8 if "Buy" in nm or "Odra" in nm else 1.0)
ax.set_ylabel("Wealth (long/cash, 10 bp)"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
plt.tight_layout()
for e in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_equity.{e}"), dpi=300)
plt.close()

# confusion matrices (accuracy and balanced-accuracy thresholds): see section 10

np.savez(os.path.join(OUT, "predictions_all_models.npz"), y=YT, dates=np.array([str(d.date()) for d in dates_v[STEPS]]),
         ens_score=ens_sc, vote=vote, qpu_scores=qpu_sc,
         **{k.replace(" ", "_").replace("(", "").replace(")", "").replace(",", ""): res[k][0] for k in res},
         **{"pred_" + k.replace(" ", "_").replace("(", "").replace(")", "").replace(",", ""): res[k][1]["acc"] for k in res})

# ================================================================== summary
summary = dict(
    N_test=int(N), up_weeks=int(YT.sum()),
    pearson_r_all=float(r_all), mae_all=float(mae_all),
    mae_per_qubit=per_q.to_dict(),
    iid_ci=dict(cls=iid_ci(res["Classical SVM"][0]).tolist(), ideal=iid_ci(res["Ideal PQK (star, 4 CZ)"][0]).tolist(),
                ens=iid_ci(ens_sc).tolist()),
    gcq_median=G[["g_star", "g_0cz", "g_qpu"]].median().to_dict(),
    target_match=float(((fwd_ret_all > 0).astype(int) == y_raw)[~np.isnan(fwd_ret_all)].mean()),
)
with open(os.path.join(OUT, "summary.json"), "w") as f:
    json.dump(summary, f, indent=2, default=float)
print(json.dumps(summary, indent=2, default=float))
# ================================================================== 9. baselines tuned on the selection period (R2.3)
# Hyperparameters of the classical baselines chosen by walk-forward AUC on the SELECTION period only
# (weeks before the split, same 52-week windows, same scaling), then frozen and evaluated on the validation period.
print(">>> 9. Classical baselines with hyperparameters tuned on the selection period")
from joblib import Parallel, delayed

X_sel_all = X_raw[valid]            # raw features for all evaluable weeks
SEL_STEPS = np.arange(W, val0)      # walk-forward steps inside the selection period


def _make(model, cfg):
    if model == "svm":
        return SVC(kernel="rbf", C=cfg["C"], gamma=cfg["gamma"])
    if model == "lr2":
        return LogisticRegression(C=cfg["C"], max_iter=5000)
    if model == "lr1":
        try:
            return LogisticRegression(C=cfg["C"], l1_ratio=1.0, solver="saga", max_iter=5000, random_state=SEED)
        except TypeError:
            return LogisticRegression(C=cfg["C"], penalty="l1", solver="liblinear", random_state=SEED)
    if model == "rf":
        return RandomForestClassifier(n_estimators=300, max_depth=cfg["max_depth"],
                                      min_samples_leaf=cfg["min_samples_leaf"], random_state=SEED, n_jobs=1)
    if model == "xgb":
        return XGBClassifier(n_estimators=cfg["n_estimators"], max_depth=cfg["max_depth"], learning_rate=0.05,
                             subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED,
                             n_jobs=1, verbosity=0)


def wf_generic(model, cfg, F, y, steps, rules=("acc",)):
    sc, preds = [], {r: [] for r in rules}
    for t in steps:
        s = StandardScaler().fit(F[t - W:t])
        Xtr, ytr = s.transform(F[t - W:t]), y[t - W:t]
        m = _make(model, cfg)
        if len(np.unique(ytr)) < 2:
            sc.append(0.0)
            for r in rules:
                preds[r].append(int(ytr[0]))
            continue
        m.fit(Xtr, ytr)
        if model == "svm":
            str_, ste = m.decision_function(Xtr), m.decision_function(s.transform(F[t:t + 1]))[0]
            grid = SVM_GRID
        else:
            str_, ste = m.predict_proba(Xtr)[:, 1], m.predict_proba(s.transform(F[t:t + 1]))[0, 1]
            if model in ("lr1", "lr2"):
                str_, ste = exact_if_null(m, ytr, str_, ste)
            grid = PROB_GRID
        sc.append(ste)
        for r in rules:
            preds[r].append(int(ste > thr_select(str_, ytr, r, grid)))
    return np.array(sc), {r: np.array(v) for r, v in preds.items()}


GRIDS = {
    "svm": [dict(C=C, gamma=g) for C in (0.5, 1.0, 5.0, 10.0, 50.0) for g in (0.01, 0.03, 0.1, 0.3)],
    "lr2": [dict(C=C) for C in (0.01, 0.1, 1.0, 10.0, 100.0)],
    "lr1": [dict(C=C) for C in (0.05, 0.1, 0.5, 1.0, 10.0)],
    "rf": [dict(max_depth=d, min_samples_leaf=l) for d in (2, 3, 5) for l in (3, 5, 10)],
    "xgb": [dict(max_depth=d, n_estimators=n) for d in (1, 2, 3) for n in (100, 200, 300)],
}
A_PRIORI = {"svm": dict(C=5.0, gamma=0.1), "lr2": dict(C=1.0), "lr1": dict(C=1.0),
            "rf": dict(max_depth=3, min_samples_leaf=5), "xgb": dict(max_depth=2, n_estimators=200)}
NAMES = {"svm": "SVM (RBF)", "lr2": "Logistic regression (L2)", "lr1": "Logistic regression (L1)",
         "rf": "Random forest", "xgb": "XGBoost"}
YSEL = y_all[SEL_STEPS]


def _sel_auc(model, cfg):
    s_, _ = wf_generic(model, cfg, X_sel_all, y_all, SEL_STEPS)
    return model, cfg, roc_auc_score(YSEL, s_)


def n_null_windows(model, cfg, F, y, steps):
    """Number of windows in which a logistic model sets all coefficients to zero (feature-free model)."""
    if model not in ("lr1", "lr2"):
        return np.nan
    n = 0
    for t in steps:
        s = StandardScaler().fit(F[t - W:t])
        n += int(not np.any(_make(model, cfg).fit(s.transform(F[t - W:t]), y[t - W:t]).coef_))
    return n


jobs = [(m, c) for m, cs in GRIDS.items() for c in cs]
sel = Parallel(n_jobs=-1)(delayed(_sel_auc)(m, c) for m, c in jobs)
SEL = pd.DataFrame([dict(Model=NAMES[m], key=m, cfg=json.dumps(c), SelectionAUC=a) for m, c, a in sel])
SEL.to_csv(os.path.join(OUT, "table_baseline_tuning_grid.csv"), index=False)
tuned_rows = []
for m in GRIDS:
    sub = SEL[SEL.key == m]
    best = sub.loc[sub.SelectionAUC.idxmax()]
    cfg = json.loads(best.cfg)
    apri = sub[sub.cfg == json.dumps(A_PRIORI[m])].SelectionAUC
    s_, p_ = wf_generic(m, cfg, Xc, yv, STEPS)
    row = metrics_row(NAMES[m] + " (tuned)", s_, p_["acc"])
    row.update(dict(Hyperparameters=", ".join(f"{k}={v}" for k, v in cfg.items()),
                    SelectionAUC_tuned=best.SelectionAUC,
                    SelectionAUC_apriori=float(apri.iloc[0]) if len(apri) else np.nan,
                    NullWindows_sel=n_null_windows(m, cfg, X_sel_all, y_all, SEL_STEPS),
                    NullWindows_val=n_null_windows(m, cfg, Xc, yv, STEPS)))
    tuned_rows.append(row)
TUNED = pd.DataFrame(tuned_rows)
TUNED.to_csv(os.path.join(OUT, "table_baselines_tuned.csv"), index=False)
print(TUNED[["Model", "Hyperparameters", "SelectionAUC_apriori", "SelectionAUC_tuned", "Accuracy", "AUC",
             "AUC_lo", "AUC_hi", "BalancedAcc", "MCC", "PT_p", "NullWindows_sel", "NullWindows_val"]].round(3).to_string())

# ================================================================== 10. stability of the selected threshold (R2.9, R2.10)
print(">>> 10. Stability of the decision threshold across windows")


def walk_svm_thr(F, rules=("acc", "bacc")):
    thr = {r: [] for r in rules}
    preds = {r: [] for r in rules}
    for t in STEPS:
        lo, hi = t - W, t
        s = StandardScaler().fit(F[lo:hi])
        m = SVC(kernel="rbf", C=5.0, gamma="scale").fit(s.transform(F[lo:hi]), yv[lo:hi])
        dtr = m.decision_function(s.transform(F[lo:hi]))
        dte = m.decision_function(s.transform(F[t:t + 1]))[0]
        for r in rules:
            th = thr_select(dtr, yv[lo:hi], r, SVM_GRID)
            thr[r].append(th); preds[r].append(int(dte > th))
    return {r: np.array(v) for r, v in thr.items()}, {r: np.array(v) for r, v in preds.items()}


THR = {"Classical SVM": walk_svm_thr(Xc), "Ideal PQK (star, 4 CZ)": walk_svm_thr(Phi_star),
       "Ideal PQK (0-CZ, product)": walk_svm_thr(Phi_0cz)}
qthr = [walk_svm_thr(QPU[r]) for r in range(QPU.shape[0])]
edge_lo, edge_hi = SVM_GRID[0], SVM_GRID[-1]
trow = []
for nm, (th, _) in list(THR.items()) + [(f"Odra 5 PQK (run {k + 1})", q) for k, q in enumerate(qthr)]:
    for r in ("acc", "bacc"):
        v = th[r]
        trow.append(dict(Model=nm, Rule=r, Median=np.median(v), Q25=np.percentile(v, 25), Q75=np.percentile(v, 75),
                         SD=v.std(), ShareAtGridEdge=np.mean((v <= edge_lo + 1e-9) | (v >= edge_hi - 1e-9)),
                         MeanAbsChange=np.mean(np.abs(np.diff(v)))))
TS = pd.DataFrame(trow)
qmask = TS.Model.str.startswith("Odra")
TSQ = TS[qmask].groupby("Rule").mean(numeric_only=True).reset_index()
TSQ.insert(0, "Model", "Odra 5 PQK (mean over 10 runs)")
TS_out = pd.concat([TS[~qmask], TSQ], ignore_index=True)
TS_out.to_csv(os.path.join(OUT, "table_threshold_stability.csv"), index=False)
print(TS_out.round(3).to_string())

# majority vote of the 10 runs under the balanced-accuracy rule
vote_bacc = (np.mean([q[1]["bacc"] for q in qthr], 0) > 0.5).astype(int)
vote_acc = (np.mean([q[1]["acc"] for q in qthr], 0) > 0.5).astype(int)

plt.rcParams.update({"font.family": "serif", "font.size": 10})
fig, axs = plt.subplots(2, 1, figsize=(6.5, 5.2), sharex=True)
for ax, r, ttl in zip(axs, ("acc", "bacc"), ("Accuracy-maximizing threshold", "Balanced-accuracy (Youden) threshold")):
    ax.plot(dates_v[STEPS], THR["Classical SVM"][0][r], color="#2ca02c", lw=1.0, label="Classical SVM")
    ax.plot(dates_v[STEPS], THR["Ideal PQK (star, 4 CZ)"][0][r], color="#1f77b4", lw=1.0, label="Ideal PQK (star)")
    ax.plot(dates_v[STEPS], np.mean([q[0][r] for q in qthr], 0), color="#9467bd", lw=1.4,
            label="Odra 5 PQK (mean of 10 runs)")
    ax.axhline(0, color="gray", ls=":", lw=0.8)
    ax.set_ylabel("Threshold on SVM score"); ax.set_title(ttl, fontsize=9); ax.grid(alpha=0.3)
axs[0].legend(fontsize=7, loc="upper right")
axs[1].set_xlabel("Test week")
plt.tight_layout()
for e in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_threshold_time.{e}"), dpi=300)
plt.close()

# confusion matrices: accuracy rule (top) and balanced-accuracy rule (bottom)
from sklearn.metrics import confusion_matrix
fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
rows_cm = [("acc", "accuracy threshold", [THR["Classical SVM"][1]["acc"], THR["Ideal PQK (star, 4 CZ)"][1]["acc"], vote_acc]),
           ("bacc", "balanced-accuracy threshold", [THR["Classical SVM"][1]["bacc"], THR["Ideal PQK (star, 4 CZ)"][1]["bacc"], vote_bacc])]
for i, (r, lab, prs) in enumerate(rows_cm):
    for j, (nm, pr) in enumerate(zip(["Classical SVM", "Ideal PQK (analytical)", "Odra 5 PQK (majority vote)"], prs)):
        ax = axs[i, j]
        cm = confusion_matrix(YT, pr)
        ax.imshow(cm, cmap="Blues")
        for (a, b), v in np.ndenumerate(cm):
            ax.text(b, a, str(v), ha="center", va="center",
                    color="white" if v > (cm.min() + cm.max()) / 2 else "black", fontsize=12)
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1]); ax.set_xticklabels(["Down", "Up"]); ax.set_yticklabels(["Down", "Up"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(f"{nm}\n{lab[0].upper() + lab[1:]}; balanced acc. {balanced_accuracy_score(YT, pr):.3f}", fontsize=8.5)
plt.tight_layout()
for e in ("png", "pdf"):
    plt.savefig(os.path.join(OUT, f"fig_confusion.{e}"), dpi=300)
plt.close()
CMX = dict(vote_acc_BA=float(balanced_accuracy_score(YT, vote_acc)), vote_bacc_BA=float(balanced_accuracy_score(YT, vote_bacc)),
           svm_bacc_BA=float(balanced_accuracy_score(YT, THR["Classical SVM"][1]["bacc"])),
           star_bacc_BA=float(balanced_accuracy_score(YT, THR["Ideal PQK (star, 4 CZ)"][1]["bacc"])),
           vote_bacc_fracup=float(vote_bacc.mean()), vote_acc_fracup=float(vote_acc.mean()))
print(CMX)

# ================================================================== 11. per-qubit MAE: spread across the 10 runs (R2.12)
print(">>> 11. Per-qubit MAE, mean and SD across runs")
mae_run = np.abs(QPU - Phi_star[None]).mean(axis=1)  # (runs, 15)
qsd = []
for b_i, b in enumerate(["X", "Y", "Z"]):
    for q in range(5):
        j = b_i * 5 + q
        qsd.append(dict(Qubit=f"q{q}" + (" (hub)" if q == HUB else ""), Basis=b,
                        MAE_mean=mae_run[:, j].mean(), MAE_sd=mae_run[:, j].std(ddof=1),
                        MAE_min=mae_run[:, j].min(), MAE_max=mae_run[:, j].max()))
QSD = pd.DataFrame(qsd)
QSD.to_csv(os.path.join(OUT, "table_qubit_mae_sd.csv"), index=False)
print(QSD.round(4).to_string())
with open(os.path.join(OUT, "extra_reference.json"), "w") as f:
    json.dump(dict(confusion=CMX, qubit_mae_sd_max=float(QSD.MAE_sd.max()), qubit_mae_sd_median=float(QSD.MAE_sd.median())), f, indent=1)

# ================================================================== 12. effect of the angular weights (R2.10) and
#                                                                      re-scoring of the selection period (R1.3, R2.7)
print(">>> 12. Optimized vs uniform angular weights, analytical star circuit, validation protocol")


def score_stats(F, y):
    steps = np.arange(W, len(y))
    sc, th, pr = [], [], []
    for t in steps:
        s = StandardScaler().fit(F[t - W:t])
        m = SVC(kernel="rbf", C=5.0, gamma="scale").fit(s.transform(F[t - W:t]), y[t - W:t])
        dtr = m.decision_function(s.transform(F[t - W:t]))
        d = m.decision_function(s.transform(F[t:t + 1]))[0]
        th.append(thr_select(dtr, y[t - W:t], "acc", SVM_GRID))
        sc.append(d); pr.append(int(d > th[-1]))
    sc, th, pr, yt = np.array(sc), np.array(th), np.array(pr), y[steps]
    lo, hi = mbb_ci(roc_auc_score, sc, y=yt)
    return dict(Weeks=len(yt), AUC=roc_auc_score(yt, sc), AUC_lo=lo, AUC_hi=hi, BalancedAcc=balanced_accuracy_score(yt, pr),
                ScoreMean=sc.mean(), ScoreSD=sc.std(), ThresholdSD=th.std(), ThresholdMeanAbsChange=np.abs(np.diff(th)).mean())


wrow = []
for nm, ang in (("optimized weights", Xq), ("uniform weights (w = 1)", Xq / np.repeat(OPT_W, 2))):
    Phi_all = pauli_features(ang)
    wrow.append(dict(Weights=nm, Period="validation", **score_stats(Phi_all[val0:], yv)))
    wrow.append(dict(Weights=nm, Period="selection", **score_stats(Phi_all[:val0], y_all[:val0])))
WT = pd.DataFrame(wrow)
WT.to_csv(os.path.join(OUT, "table_weights.csv"), index=False)
print(WT.round(3).to_string())

print(">>> done:", OUT)
