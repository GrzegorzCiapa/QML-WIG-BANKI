"""
Model 6, Stage 2: evolutionary optimization of the angular weights (Section 7.2 of the manuscript).

Reproduces the published weights (0.10, 0.88, 0.26, 1.00, 0.98) and the selection-period scores 0.5992
(best candidate after the first iteration) and 0.6066 (final weights). Only weeks before the split are used.

Objective: mean ROC AUC over TimeSeriesSplit(3) folds of the 365 selection weeks for an in-fold standardized
RBF-SVM on the 15 noiseless Pauli features, maximized over C in {0.1, 1, 5} with gamma = "scale".
Optimizer: scipy differential_evolution, bounds [0.1, 1.0] for the four peripheral qubits, hub weight fixed
to 1, maxiter=5, popsize=4, seed=42.

Input:   data/dataset_final.csv, data/split_config.json
Output:  wyniki_recenzja/table_model6_weights.csv
Run:     python model6_weights.py   (less than a minute)
"""
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "wyniki_recenzja")
LOOKBACK = 52
N_QUBITS = 5
HUB = 3
BANKS = ["pbv_pko", "pbv_peo", "pbv_san", "pbv_ing", "pbv_mbk"]                # Ry, qubits q0..q4
MACRO = ["zmiennosc", "rentownosc_10y", "wig20", "wibor_3m", "eurpln"]         # Rz, qubits q0..q4
C_GRID = (0.1, 1.0, 5.0)


def causal_angles(x):
    """Min-max scaling to [0, 2 pi] with the preceding 52 weeks, clipped."""
    out = []
    for t in range(LOOKBACK, len(x)):
        past = x[t - LOOKBACK:t]
        lo, hi = past.min(0), past.max(0)
        rng = np.where(hi - lo == 0, 1e-8, hi - lo)
        out.append(np.clip((x[t] - lo) / rng * 2 * np.pi, 0, 2 * np.pi))
    return np.array(out)


def pauli_features(theta, phi, hub):
    """<X>, <Y>, <Z> of every qubit after Ry(theta) Rz(phi) on each qubit and CNOTs from the hub."""
    n, dim = len(theta), 2 ** N_QUBITS
    state = np.ones((n, 1), complex)
    for q in range(N_QUBITS):                                                  # q0 = most significant bit
        amp = np.stack([np.cos(theta[:, q] / 2) * np.exp(-0.5j * phi[:, q]),
                        np.sin(theta[:, q] / 2) * np.exp(0.5j * phi[:, q])], axis=1)
        state = np.einsum("ni,nj->nij", state, amp).reshape(n, -1)
    idx = np.arange(dim)

    def bit(q):
        return (idx >> (N_QUBITS - 1 - q)) & 1

    for q in range(N_QUBITS):
        if q != hub:
            state = state[:, np.where(bit(hub) == 1, idx ^ (1 << (N_QUBITS - 1 - q)), idx)]
    feats = np.zeros((n, 3 * N_QUBITS))
    for q in range(N_QUBITS):
        flipped = state[:, idx ^ (1 << (N_QUBITS - 1 - q))]
        feats[:, 3 * q] = (state.conj() * flipped).sum(1).real
        feats[:, 3 * q + 1] = (state.conj() * np.where(bit(q) == 0, -1j, 1j) * flipped).sum(1).real
        feats[:, 3 * q + 2] = (np.abs(state) ** 2 * (1 - 2 * bit(q))).sum(1)
    return feats


def main():
    with open(os.path.join(DATA, "split_config.json")) as f:
        split = json.load(f)["split_idx"]
    df = pd.read_csv(os.path.join(DATA, "dataset_final.csv"), index_col=0, parse_dates=True).iloc[:split]
    angles = causal_angles(df[BANKS + MACRO].values)
    y = df["target_y"].astype(int).values[LOOKBACK:]
    theta, phi = angles[:, :N_QUBITS], angles[:, N_QUBITS:]
    folds = list(TimeSeriesSplit(n_splits=3).split(theta))

    def cv_auc(peripheral):
        w = np.insert(np.asarray(peripheral, float), HUB, 1.0)
        feats = pauli_features(theta * w, phi * w, HUB)
        auc = np.zeros((len(C_GRID), len(folds)))
        for j, (tr, te) in enumerate(folds):
            sc = StandardScaler().fit(feats[tr])
            for i, c in enumerate(C_GRID):
                clf = SVC(kernel="rbf", C=c, gamma="scale").fit(sc.transform(feats[tr]), y[tr])
                auc[i, j] = roc_auc_score(y[te], clf.decision_function(sc.transform(feats[te])))
        return auc.mean(1).max()

    rows = []

    def log(stage, peripheral):
        w = np.insert(np.asarray(peripheral, float), HUB, 1.0)
        rows.append(dict(Stage=stage, **{f"w_q{q}": w[q] for q in range(N_QUBITS)}, CV_AUC=cv_auc(peripheral)))

    log("uniform weights", np.ones(N_QUBITS - 1))
    res = differential_evolution(lambda w: -cv_auc(w), [(0.1, 1.0)] * (N_QUBITS - 1), maxiter=5, popsize=4, seed=42,
                                 callback=lambda xk, convergence=None: log(f"iteration {len(rows)}", xk))
    log("final weights", res.x)
    table = pd.DataFrame(rows)
    table.to_csv(os.path.join(OUT, "table_model6_weights.csv"), index=False)
    print(f"{len(y)} selection weeks")
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
