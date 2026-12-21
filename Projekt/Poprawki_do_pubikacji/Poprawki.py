import os
import glob
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score, matthews_corrcoef, 
    confusion_matrix, balanced_accuracy_score, roc_curve
)

# ==========================================
# 1. KONFIGURACJA I WCZYTANIE DANYCH
# ==========================================
print(">>> Wczytywanie danych...")

# Ustalenie folderu roboczego (folder skryptu)
try:
    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
except NameError:
    SCRIPT_DIR = os.getcwd()

def sp(*parts):
    return os.path.join(SCRIPT_DIR, *parts)

with open(sp("split_config.json")) as f:
    split_cfg = json.load(f)

df = pd.read_csv(sp("dataset_final.csv"), index_col=0)
SPLIT_IDX = split_cfg["split_idx"]
TRAIN_WINDOW = 52

FEATURES_MAP = [
    'pbv_pko', 'zmiennosc',
    'pbv_peo', 'rentownosc_10y',
    'pbv_san', 'wig20',
    'pbv_ing', 'wibor_3m',
    'pbv_mbk', 'eurpln'
]
X_raw = df[FEATURES_MAP].values
y_raw = df["target_y"].astype(int).values

# Kroczące skalowanie cech kwantowych (MinMax -> [0, 2pi]) - eliminacja wycieku danych
valid_indices = []
X_norm_list = []
for t in range(TRAIN_WINDOW, len(X_raw)):
    past_window = X_raw[t - TRAIN_WINDOW: t]
    min_vals = past_window.min(axis=0)
    max_vals = past_window.max(axis=0)
    range_vals = np.where((max_vals - min_vals) == 0, 1e-8, max_vals - min_vals)
    current_scaled = ((X_raw[t] - min_vals) / range_vals) * (2 * np.pi)
    X_norm_list.append(np.clip(current_scaled, 0.0, 2 * np.pi))
    valid_indices.append(t)

X_classical_valid = X_raw[valid_indices]
X_quantum_base = np.array(X_norm_list)
y = y_raw[valid_indices]

# Ustalenie momentu cięcia na okres walidacyjny
val_start_pos = next((i for i, t in enumerate(valid_indices) if t >= SPLIT_IDX), None)
y_val = y[val_start_pos:]
total_steps_eval = len(y_val)

print(f">>> Liczba tygodni walidacyjnych: {total_steps_eval}")

# ==========================================
# 2. SYMULACJA IDEALNEGO PQK (STATEVECTOR - BEZ SZUMU)
# ==========================================
print(">>> Generowanie macierzy Ideal PQK (Statevector)...")

def get_ideal_pqk_features(X_angles):
    """Matematyczna symulacja obwodu kwantowego topologii gwiazdy (hub=3)."""
    N = len(X_angles)
    Phi_ideal = np.zeros((N, 15))
    hub = 3
    for i in range(N):
        theta_y, theta_z = np.zeros(5), np.zeros(5)
        for j in range(5):
            theta_y[j] = X_angles[i, 2*j]
            theta_z[j] = X_angles[i, 2*j+1]
            
        exp_Z0 = np.cos(theta_y)
        exp_X0 = np.sin(theta_y) * np.cos(theta_z)
        exp_Y0 = np.sin(theta_y) * np.sin(theta_z)
        
        prod_X_not_hub = np.prod([exp_X0[k] for k in range(5) if k != hub])
        
        for q in range(5): # X observables
            Phi_ideal[i, q] = exp_X0[hub] * prod_X_not_hub if q == hub else exp_X0[q]
        for q in range(5): # Y observables
            Phi_ideal[i, 5 + q] = exp_Y0[hub] * prod_X_not_hub if q == hub else exp_Y0[q] * exp_Z0[hub]
        for q in range(5): # Z observables
            Phi_ideal[i, 10 + q] = exp_Z0[hub] if q == hub else exp_Z0[q] * exp_Z0[hub]
            
    return Phi_ideal

OPTIMAL_WEIGHTS = [0.10, 0.88, 0.26, 1.00, 0.98]
multipliers = np.repeat(OPTIMAL_WEIGHTS, 2)
Phi_ideal_ALL = get_ideal_pqk_features(X_quantum_base * multipliers)

# ==========================================
# 3. WCZYTANIE FIZYCZNYCH POMIARÓW Z QPU ODRA
# ==========================================
qpu_files = sorted(glob.glob(sp("qpu_phi_VALIDATION_run_*_hub3_0.10_0.88_0.26_1.00_0.98.csv")), 
                   key=lambda x: int(x.split("run_")[1].split("_")[0]))
if not qpu_files:
    raise FileNotFoundError("Nie znaleziono plików QPU w folderze skryptu!")
qpu_runs_arr = np.stack([pd.read_csv(f, index_col=0).values for f in qpu_files], axis=0)

# ==========================================
# 4. DETERMINISTYCZNA PĘTLA WALK-FORWARD
# ==========================================
print(">>> Rozpoczynam klasyfikację SVM...")

y_true_eval = []
cls_probs, cls_preds = [], []
ideal_probs, ideal_preds = [], []
qpu_probs_all = [[] for _ in range(10)]
qpu_preds_all = [[] for _ in range(10)]

X_cls_cut = X_classical_valid[val_start_pos:]

def fit_and_predict(X_train, X_test, y_train):
    """Trenuje SVM i wyznacza próg na podstawie decision_function, aby zachować determinizm."""
    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)
    
    # Równe parametry dla wszystkich podejść (C=5, brak Probability=True aby wyeliminować losowość Platta)
    svm = SVC(kernel="rbf", C=5.0, gamma="scale", probability=False, random_state=42)
    svm.fit(X_tr_sc, y_train)
    
    dec_tr = svm.decision_function(X_tr_sc)
    best_thresh, best_acc = 0.0, 0
    # Przeszukiwanie progu blisko 0 (gdyż używamy decision_function)
    for th in np.arange(-1.0, 1.0, 0.05):
        acc = accuracy_score(y_train, (dec_tr > th).astype(int))
        if acc > best_acc:
            best_acc, best_thresh = acc, th
            
    dec_te = svm.decision_function(X_te_sc)[0]
    return dec_te, 1 if dec_te > best_thresh else 0

for step, t in enumerate(range(TRAIN_WINDOW, len(y_val))):
    curr_global_idx = val_start_pos + t
    y_tr = y_val[t - TRAIN_WINDOW: t]
    y_te = y_val[t]
    y_true_eval.append(y_te)
    
    # 1. Classical SVM (Surowe 10 cech)
    c_prob, c_pred = fit_and_predict(X_cls_cut[t - TRAIN_WINDOW: t], X_cls_cut[t: t + 1], y_tr)
    cls_probs.append(c_prob)
    cls_preds.append(c_pred)
    
    # 2. Ideal PQK
    i_prob, i_pred = fit_and_predict(Phi_ideal_ALL[curr_global_idx - TRAIN_WINDOW : curr_global_idx], 
                                     Phi_ideal_ALL[curr_global_idx : curr_global_idx + 1], y_tr)
    ideal_probs.append(i_prob)
    ideal_preds.append(i_pred)
    
    # 3. Odra QPU (10 niezależnych przebiegów)
    for r in range(10):
        q_prob, q_pred = fit_and_predict(qpu_runs_arr[r][t - TRAIN_WINDOW: t], qpu_runs_arr[r][t: t + 1], y_tr)
        qpu_probs_all[r].append(q_prob)
        qpu_preds_all[r].append(q_pred)

y_true_eval = np.array(y_true_eval)
qpu_probs_ensemble = np.mean(qpu_probs_all, axis=0)

# ==========================================
# 5. WYLICZENIE METRYK I BOOTSTRAP (DELONG APPROX)
# ==========================================
print(">>> Obliczanie przedziałów ufności (Bootstrap 10 000 iteracji)...")
n_bootstraps = 10000
rng = np.random.RandomState(42)

def comp_ci(y_true, y_pred):
    scores = []
    for _ in range(n_bootstraps):
        idx = rng.randint(0, len(y_true), len(y_true))
        if len(np.unique(y_true[idx])) < 2: continue
        scores.append(roc_auc_score(y_true[idx], y_pred[idx]))
    scores = np.sort(scores)
    return scores[int(0.025 * len(scores))], scores[int(0.975 * len(scores))]

ci_cls = comp_ci(y_true_eval, np.array(cls_probs))
ci_ideal = comp_ci(y_true_eval, np.array(ideal_probs))
ci_qpu = comp_ci(y_true_eval, qpu_probs_ensemble)

# Bootstrap p-value (czy QPU jest istotnie różne od klasycznego?)
diffs = []
base_diff = roc_auc_score(y_true_eval, qpu_probs_ensemble) - roc_auc_score(y_true_eval, cls_probs)
for _ in range(n_bootstraps):
    idx = rng.randint(0, len(y_true_eval), len(y_true_eval))
    if len(np.unique(y_true_eval[idx])) < 2: continue
    diffs.append(roc_auc_score(y_true_eval[idx], qpu_probs_ensemble[idx]) - roc_auc_score(y_true_eval[idx], np.array(cls_probs)[idx]))
diffs = np.array(diffs)
p_value = np.sum(diffs <= 0) / len(diffs) if base_diff > 0 else np.sum(diffs >= 0) / len(diffs)

print("\n================ PODSUMOWANIE WYNIKÓW ================")
def print_metrics(name, preds, probs, ci=None):
    print(f"\n{name}")
    print(f"  Accuracy:  {accuracy_score(y_true_eval, preds):.4f}")
    print(f"  AUC ROC:   {roc_auc_score(y_true_eval, probs):.4f}" + (f"  95% CI: [{ci[0]:.3f}, {ci[1]:.3f}]" if ci else ""))
    print(f"  F1 Score:  {f1_score(y_true_eval, preds, zero_division=0):.4f}")
    print(f"  B. Acc:    {balanced_accuracy_score(y_true_eval, preds):.4f}")
    print(f"  MCC:       {matthews_corrcoef(y_true_eval, preds):.4f}")

print_metrics("Always Up (Naive Benchmark)", np.ones_like(y_true_eval), np.ones_like(y_true_eval)*0.5)
print_metrics("Classical SVM (10 raw features)", cls_preds, cls_probs, ci_cls)
print_metrics("Ideal PQK + SVM (Statevector)", ideal_preds, ideal_probs, ci_ideal)

q_acc = [accuracy_score(y_true_eval, p) for p in qpu_preds_all]
q_auc = [roc_auc_score(y_true_eval, p) for p in qpu_probs_all]
q_f1 = [f1_score(y_true_eval, p, zero_division=0) for p in qpu_preds_all]
q_mcc = [matthews_corrcoef(y_true_eval, p) for p in qpu_preds_all]
q_bacc = [balanced_accuracy_score(y_true_eval, p) for p in qpu_preds_all]

print(f"\nPhysical PQK + SVM (Odra 5 - 10 Runs Avg)")
print(f"  Accuracy:  {np.mean(q_acc):.4f} ± {np.std(q_acc):.4f}")
print(f"  AUC ROC:   {np.mean(q_auc):.4f} ± {np.std(q_auc):.4f}  (Ensemble AUC: {roc_auc_score(y_true_eval, qpu_probs_ensemble):.4f}, 95% CI: [{ci_qpu[0]:.3f}, {ci_qpu[1]:.3f}])")
print(f"  F1 Score:  {np.mean(q_f1):.4f} ± {np.std(q_f1):.4f}")
print(f"  B. Acc:    {np.mean(q_bacc):.4f} ± {np.std(q_bacc):.4f}")
print(f"  MCC:       {np.mean(q_mcc):.4f} ± {np.std(q_mcc):.4f}")

print(f"\nTest istotności (QPU Ensemble vs Classical SVM): p-value = {p_value:.4f}")

# ==========================================
# 6. WYKRESY (MACIERZE POMYŁEK I KRZYWE ROC)
# ==========================================
print("\n>>> Generowanie wykresów...")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
models = [("Classical SVM", cls_preds), ("Ideal PQK", ideal_preds), ("Odra 5 PQK (Run 1)", qpu_preds_all[0])]
for ax, (name, preds) in zip(axes, models):
    cm = confusion_matrix(y_true_eval, preds)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
    ax.set_title(f"{name}\nBalanced Acc: {balanced_accuracy_score(y_true_eval, preds):.3f}", fontweight='bold')
    ax.set_xlabel('Predicted Label')
    ax.set_ylabel('True Label')
plt.tight_layout()
plt.savefig(sp("confusion_matrices_revised.png"), dpi=300)
plt.close()

plt.figure(figsize=(8, 6))
fpr_c, tpr_c, _ = roc_curve(y_true_eval, cls_probs)
fpr_i, tpr_i, _ = roc_curve(y_true_eval, ideal_probs)
fpr_q, tpr_q, _ = roc_curve(y_true_eval, qpu_probs_ensemble)

plt.plot(fpr_c, tpr_c, color='#27ae60', lw=2, label=f"Classical SVM (AUC={roc_auc_score(y_true_eval, cls_probs):.3f})")
plt.plot(fpr_i, tpr_i, color='#2980b9', lw=2, label=f"Ideal PQK (AUC={roc_auc_score(y_true_eval, ideal_probs):.3f})")
plt.plot(fpr_q, tpr_q, color='#8e44ad', lw=2, label=f"Odra 5 PQK Ens (AUC={roc_auc_score(y_true_eval, qpu_probs_ensemble):.3f})")
plt.plot([0, 1], [0, 1], color='black', lw=1, linestyle='--')

plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate', fontsize=12)
plt.ylabel('True Positive Rate', fontsize=12)
plt.title('ROC Curves (Out-of-Sample Validation)', fontsize=14, fontweight='bold')
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig(sp("roc_curves_revised.png"), dpi=300)
plt.close()

print(f">>> Gotowe! Pliki zapisano w folderze {SCRIPT_DIR}.")