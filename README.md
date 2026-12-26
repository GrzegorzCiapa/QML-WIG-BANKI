# Projected Quantum Kernels on the Odra 5 Quantum Computer

Code, data and hardware measurements for the paper

> J. Olik, G. Ciapa, M. A. Kucharski, R. Idzikowski,
> **"Financial Time Series Forecasting via Projected Quantum Kernels: An Empirical Evaluation on Odra 5 Quantum Computer"**,
> *AI* (MDPI), manuscript ai-4680325, under review (revised version, December 2026).

The study tests a hybrid quantum–classical pipeline on **Odra 5**, a 5-qubit superconducting quantum computer of the IQM Spark class at Wrocław University of Science and Technology. Ten weekly features (the price-to-book ratios of five Polish banks and five macroeconomic factors) are encoded on five qubits. Single-qubit Pauli expectation values are measured on the quantum processor (QPU), and the resulting 15-dimensional projected quantum kernel (PQK) representation is passed to a classical RBF support vector machine (SVM). The SVM predicts whether a synthetic Polish bank-sector index rises or falls in the next week.

**Main result.** The QPU features are accurate and stable across repeated runs, but no model, quantum or classical, beats the naive "always up" rule out of sample.

## Key findings

- **Hardware fidelity.** Over 10 runs, the measured features agree with their noiseless analytical values with a pooled Pearson correlation of 0.998 and a mean absolute error (MAE) of 0.041. The run-to-run spread (0.016) is close to the shot-noise level (0.014); the remaining error is systematic (0.039) and smallest on the hub qubit q3 (0.020).
- **No predictive edge.** All models reach out-of-sample AUC values between 0.42 and 0.48, and every 95% moving-block bootstrap interval includes 0.5. No model exceeds the accuracy of the always-up rule (0.596), and no Pesaran–Timmermann test is significant (all p > 0.4).
- **Shots.** Reducing the budget from 4000 to 500 shots per observable leaves the forecasting results essentially unchanged.
- **Entanglement.** Removing the entangling layer changes the features strongly (MAE 0.285 between the two circuits) but not the forecasts: AUC 0.459 versus 0.454 analytically, and 0.456 versus 0.477 on the QPU (majority vote).
- **Readout.** Measuring all qubits in three global settings (X⊗5, Y⊗5, Z⊗5) instead of 15 single-observable circuits gives equivalent results with one fifth of the circuit executions.
- **Kernel geometry.** The geometric difference g_CQ between the PQK and the classical RBF kernel is of the order of √M (median 8.3 for the star circuit, 6.2 without entanglement, √52 ≈ 7.2), so the kernel geometry does not rule out an advantage, but none appears in the out-of-sample results.

## Method

```mermaid
flowchart LR
    A["10 weekly features<br/>5 bank P/BV ratios<br/>+ 5 macro factors"] --> B["Causal min-max scaling<br/>to [0, 2π] on the<br/>previous 52 weeks"]
    B --> C["Dense angle encoding<br/>Ry(bank), Rz(macro)<br/>on 5 qubits"]
    C --> D["Star entangling layer<br/>CNOT from hub q3<br/>(4 native CZ gates)"]
    D --> E["Odra 5 QPU<br/>⟨X⟩, ⟨Y⟩, ⟨Z⟩ of each qubit<br/>4000 shots"]
    E --> F["15 Pauli features"]
    F --> G["RBF-SVM<br/>52-week walk-forward"]
    G --> H["Up or down<br/>next week"]
```

Each qubit carries one bank–macro pair. The bank P/BV ratio enters through an $R_y$ rotation and the macroeconomic factor through an $R_z$ rotation, both scaled by a qubit weight $w_i$:

$$\lvert\psi_i\rangle = R_z\big(w_i\,\tilde{x}^{(i)}_{\text{macro}}\big)\,R_y\big(w_i\,\tilde{x}^{(i)}_{\text{bank}}\big)\lvert 0\rangle, \qquad U_{\text{ent}} = \prod_{k \in \{0,1,2,4\}} \text{CNOT}(3, k).$$

| Qubit | Bank ($R_y$) | Macroeconomic factor ($R_z$) | Weight $w_i$ |
| --- | --- | --- | --- |
| q0 | PKO BP P/BV | WIG20 20-day realized volatility | 0.10 |
| q1 | Pekao P/BV | 10-year Polish government bond yield | 0.88 |
| q2 | Santander Bank Polska P/BV | WIG20 index | 0.26 |
| **q3 (hub)** | ING Bank Śląski P/BV | WIBOR 3M | 1.00 |
| q4 | mBank P/BV | EUR/PLN | 0.98 |

![Star-topology feature map](obwody/circuit_star_topology.png)

The hub qubit coincides with the central qubit of the Odra 5 star topology, so the entangling layer needs no SWAP gates. The 15 expectation values are standardized within each training window and passed to an RBF-SVM (C = 5, γ = `scale`). The decision threshold on the SVM score is chosen in each training window to maximize accuracy.

**Data and validation protocol**

- 615 weekly observations (Friday close) from 2014-12-05 to 2026-09-11.
- Target: 1 if the synthetic bank-sector index rises over the next week, 0 otherwise. The index is an equal-weighted average of the daily percentage changes of the five P/BV series, rebalanced daily, base 1000, without dividends (Eq. 1 of the paper).
- P/BV ratios are normalized with a causal expanding median; the volatility feature is the 20-day annualized realized volatility of WIG20.
- Chronological split at week 417 (2022-12-02). The earlier **selection period** was used only to choose the hub qubit, the bank–macro pairing and the qubit weights. The **validation period** has 198 weeks; with a 52-week rolling training window this gives 146 out-of-sample test weeks (2023-12-01 to 2026-09-11, 87 of them up).
- Hardware: 10 runs in September 2026 (15 circuits per week, 2970 circuits per run, 4000 shots). In December 2026, two additional experiments with 3 runs each (594 circuits per run): the circuit without entanglement (0-CZ) and the star circuit with three-setting readout.

## Results

Out-of-sample validation, 146 test weeks. Brackets: 95% moving-block bootstrap intervals (block length 12 weeks, 10,000 resamples). Full metrics are in Tables 4 and 9 of the paper and in `analiza/wyniki_recenzja/`.

| Model | Accuracy | AUC [95% CI] |
| --- | --- | --- |
| Always up (naive) | 0.596 | 0.500 |
| SVM (RBF) on the 10 raw features | 0.507 | 0.421 [0.363, 0.516] |
| Logistic regression (L2) | 0.500 | 0.470 [0.362, 0.547] |
| Logistic regression (L1) | 0.500 | 0.470 [0.380, 0.549] |
| Random forest | 0.486 | 0.474 [0.383, 0.567] |
| XGBoost | 0.514 | 0.451 [0.359, 0.541] |
| Ideal PQK, star circuit (analytical) | 0.479 | 0.454 [0.382, 0.555] |
| Ideal PQK, 0-CZ circuit (analytical) | 0.466 | 0.459 [0.380, 0.579] |
| Odra 5 PQK, 10 runs (mean ± SD) | 0.519 ± 0.029 | 0.478 ± 0.020 |
| Odra 5 PQK, majority vote of 10 runs | 0.534 | 0.477 [0.413, 0.568] |
| Odra 5 PQK, 0-CZ, majority vote of 3 runs | 0.473 | 0.456 [0.376, 0.578] |
| Odra 5 PQK, star, three-setting readout, majority vote of 3 runs | 0.521 | 0.465 [0.399, 0.575] |

With 10 basis points per position change, no long/cash strategy reaches the Sharpe ratio of buy-and-hold (1.20). The QPU majority vote comes closest (1.11), but the average single QPU run (0.90) is comparable to the best classical baselines, and the vote was defined after observing the individual runs.

![ROC curves with bootstrap bands](analiza/wyniki_recenzja/fig_roc_bands.png)

## Repository structure

```
.
├── analiza/                     analyses of the revised manuscript
│   ├── revision_analyses.py     reproduces Tables 4–9 and Figures 6–11
│   ├── model6_weights.py        reproduces the weight optimization of Model 6 (Section 7.2)
│   ├── design_choices.py        reproduces Table 10 (circuits, depths and classifiers under one protocol)
│   ├── data/                    inputs: weekly dataset, weekly benchmark, QPU features, raw counts
│   └── wyniki_recenzja/         outputs: CSV tables, figures (PNG/PDF), summary.json
├── odra/                        hardware experiments added in the revision
│   ├── odra_revision_runs.py    0-CZ ablation and three-setting readout on Odra 5
│   ├── diag_odra.py             connection test (one Bell circuit)
│   ├── dataset_final.csv        weekly dataset (same as analiza/data/)
│   └── split_config.json        selection/validation split
├── obwody/                      circuit diagrams (Figures 4 and 5)
│   └── graficznietopologia_rev.py
├── Projekt/                     original development code, Models 1–7 of the paper
├── requirements.txt             analysis environment
└── requirements-hardware.txt    Qiskit and IQM client for QPU runs
```

Folder names are in Polish: *analiza* = analysis, *odra* = Odra 5 runs, *obwody* = circuits, *wyniki_recenzja* = revision results, *Projekt* = project.

### Data files

| File | Content |
| --- | --- |
| `analiza/data/dataset_final.csv` | 615 weekly rows: 5 normalized P/BV ratios, WIBOR 3M, 10-year yield, EUR/PLN, WIG20, WIG20 volatility, target |
| `analiza/data/benchmark_weekly.csv` | synthetic bank-sector benchmark: last value of each week ending on Friday, 2014-12-05 to 2026-09-18. It compounds the equal-weighted daily % changes of the five P/BV series, starting from 1000 on the first common session (Eq. 1 in the paper). Two weeks without a common session (2015-08-07, 2018-04-13) are empty |
| `analiza/data/split_config.json` | split index (417) and date (2022-12-02) |
| `analiza/data/qpu_phi_VALIDATION_run_*_hub3_*.csv` | 10 main hardware runs: 198 validation weeks × 15 Pauli expectation values (15-circuit readout) |
| `analiza/data/qpu_phi_0CZ_run_*.csv`, `qpu_phi_STAR3B_run_*.csv` | additional hardware runs, 3 each: 0-CZ circuit and star circuit with three-setting readout |
| `analiza/data/qpu_phi_exploration_*.csv` | hardware runs of the exploration phase (September 2026, 4000 shots, earlier feature pairing): ring circuit (615 weeks) and star circuit with hub q0, q1 and q4 (563 weeks each) |
| `analiza/data/counts_{0CZ,STAR3B}_run_*.json` | raw measurement counts of the additional runs: 594 circuits per run, ordered week by week as X, Y, Z settings; bitstrings in Qiskit order (qubit 0 is the rightmost bit) |

Columns of every `qpu_phi_*.csv` file: 0–4 = ⟨X⟩ of qubits q0–q4, 5–9 = ⟨Y⟩, 10–14 = ⟨Z⟩.

The raw daily series (P/BV of the five banks, WIG20, EUR/PLN, WIBOR 3M) and the 10-year bond yields are not included: they come from [stooq.pl](https://stooq.pl) and are subject to its terms of service regarding redistribution. The analyses in `analiza/` do not need them.

## Reproducing the results

The analyses need no quantum hardware: they use the recorded QPU features in `analiza/data/`.

```bash
git clone https://github.com/GrzegorzCiapa/QML-WIG-BANKI.git
cd QML-WIG-BANKI
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd analiza
python revision_analyses.py        # about 25 minutes on 4 CPU cores
QUICK=1 python revision_analyses.py   # quick check with fewer bootstrap resamples
                                      # (PowerShell: $env:QUICK=1; python revision_analyses.py)
```

| Paper item | Output in `analiza/wyniki_recenzja/` |
| --- | --- |
| Table 4: main comparison, bootstrap intervals, Pesaran–Timmermann test | `table_main.csv`, `table_qpu_per_run.csv`, `table_odra_new_summary.csv` |
| Baselines tuned on the selection period (Section 7.3.1) | `table_baselines_tuned.csv`, `table_baseline_tuning_grid.csv` |
| Figures 6 and 7: confusion matrices, ROC curves with bands | `fig_confusion.png`, `fig_roc_bands.png` |
| Table 5 and Figure 8: threshold rules and threshold stability | `table_threshold.csv`, `table_threshold_stability.csv`, `fig_threshold_time.png` |
| Sections 7.2 and 7.3.2: optimized vs uniform weights, selection period scored with the validation protocol | `table_weights.csv` |
| Section 7.2: weight optimization of Model 6 (run `python model6_weights.py`, under a minute) | `table_model6_weights.csv` |
| Table 6 and Figure 9: economic evaluation (costs of 0 and 10 bp) | `table_economic.csv`, `fig_equity.png` |
| Table 7: per-qubit hardware error, shot noise versus systematic error | `table_qubit_mae.csv`, `table_qubit_mae_sd.csv`, `table_noise_decomp.csv` |
| Table 8 and Figure 10: number of shots | `table_shots.csv`, `fig_shots.png` |
| Figure 11: geometric difference g_CQ | `table_gcq.csv`, `table_gcq_per_window.csv`, `fig_gcq.png` |
| Section 7.3.8: four-week horizon | `table_horizon4.csv` |
| Table 9: additional Odra 5 runs | `table_odra_new.csv`, `table_odra_new_summary.csv`, `table_odra_new_qubit_mae.csv`, `odra_new_reference.json` |
| Table 10 and Section 7.3.10: design choices of the exploration phase, retained signal amplitude per circuit (run `python design_choices.py`, about 3 minutes) | `table_design_choices.csv`, `table_hardware_amplitude.csv` |

All models use the same 52-week walk-forward windows, standardization inside each window and a decision threshold chosen on each training window. Random seeds are fixed (42). When a strongly L1-penalized logistic regression sets every coefficient to zero in a window, the exact prediction of that window (its share of up weeks) is used instead of the solver's approximate intercept, so the results do not depend on solver noise. Results can still differ in the fourth decimal between library versions; `requirements.txt` lists the versions used for the paper.

The circuit diagrams are drawn by `python obwody/graficznietopologia_rev.py` (requires the hardware requirements), which also prints the reference transpilation: 4 CZ gates for the star circuit and 11 for the ring circuit.

## Running on Odra 5

Running circuits on the QPU requires access to an IQM server. Install the hardware requirements and create a file `token.env` next to the script:

```
SERVER=<address of the IQM server>
IQM_TOKEN=<your API token>
```

The scripts in `Projekt/` read the token from a variable called `TOKEN` instead; the scripts in `odra/` accept either name. Define only one of them: recent IQM clients raise a "mixed sources" configuration error when a token is passed in code while `IQM_TOKEN` is also set. **Never commit `token.env`**; it is excluded by `.gitignore`.

```bash
pip install -r requirements-hardware.txt
cd odra
python diag_odra.py                                  # connection test: library versions, one Bell circuit
python odra_revision_runs.py --exp 0CZ --runs 1 --dry   # same circuits on the local Aer simulator, no QPU
python odra_revision_runs.py --exp 0CZ --runs 3      # circuit without entanglement
python odra_revision_runs.py --exp STAR3B --runs 3   # star circuit, three-setting readout
```

Each hardware run sends 594 circuits (3 measurement settings × 198 weeks) in batches of 50 with 4000 shots and took 34–39 minutes including queueing. A run whose output already exists is skipped, so an interrupted experiment can be restarted. Simulator runs write `aer_phi_*` and `aer_counts_*` files, which never replace hardware results. To analyse new hardware runs, copy the resulting `qpu_phi_*.csv` and `counts_*.json` files to `analiza/data/` and run `revision_analyses.py` again.

The 10 main runs were produced by `Projekt/big_bank_9)Iteracja10nowewagi/big-bank_9)iteracja10_nowe_wagi.py` with Qiskit 1.2.4, Qiskit Aer 0.15.1 and IQM Client 33.0.2 (15 single-observable circuits per week, batches of 50, 4000 shots). The script expects `dataset_final.csv`, `split_config.json` and `token.env` in its folder. It reuses existing `qpu_phi_VALIDATION_*` files instead of calling the QPU, but it connects to the IQM server at start-up; to recompute the metrics without QPU access, use `analiza/revision_analyses.py`. The December runs used Qiskit 2.1.2 and IQM Client 36.0.0.

## Development history (`Projekt/`)

The paper describes how the architecture evolved (Models 1–5), how the hub and weights were selected (Model 6) and the final hardware validation (Model 7). The folders below keep that history; they are not needed to reproduce the reported results. Early iterations explored architectural choices on the full data set, which is why the final evaluation uses a strict selection–validation split (see the discussion of residual selection bias in Section 7.2 of the paper). Section 7.3.10 and `analiza/design_choices.py` re-evaluate these choices under one protocol.

| Folder | Paper | Content |
| --- | --- | --- |
| `big_bank_1)` | Model 1 | data preparation, synthetic benchmark, first PQK prototype with ring entanglement. The raw series are not included, so the data-preparation cells of the notebook need the files from stooq.pl; `Dane/` holds the processed data |
| `big_bank_2)Hiperparametry` | Model 2 | hyperparameter tuning inside each rolling window (104 weeks; no gain, rejected) |
| `big_bank_3)Warstwy` | Model 3 | data re-uploading depth, L = 1–3 layers |
| `big_bank_4)TopologiaGwiazdy` | Model 4 | entangling layer matched to the native star topology |
| `big_bank_5)XGBoost` | Model 5 | tree ensembles on the Pauli features, including spherical coordinates |
| `big_bank_6)GPC` | – | Gaussian process classifier and voting ensembles (exploratory, not reported) |
| `big_bank_7)Minipoprawki_Do_Topologii` | – | star-topology refinements: error handling, probability outputs, alternative hub qubits (exploratory) |
| `big_bank_8)Hub+Wagi(na zbiorze tylko testowym)` | Model 6 | hub and pairing selection on the selection period: ranking of all 600 configurations (5 hubs × 120 bank–macro pairings, Table 3). The original search script is not available (the notebook file is empty), so the ranking cannot be recomputed exactly; the weight optimization is reproduced by `analiza/model6_weights.py` |
| `big_bank_9)Iteracja10nowewagi` | Model 7 | final pipeline: 10 hardware runs on the validation period, per-week predictions, statistical tests |
| `big_bank_10)Zmiana_zbiorów` | – | the same pipeline with an alternative split at week 474 (2024-01-05); exploratory, not reported |
| `Poprawki_do_pubikacji` | – | metrics and figures of the originally submitted version, superseded by `analiza/` |
| `Graficznie topologie` | – | first version of the circuit diagrams, superseded by `obwody/` |
| `Wykresy projekt` | – | figures from the development phase |

## Citation

If you use this code or data, please cite the paper. The entry will be updated with the volume and DOI after publication.

```bibtex
@article{olik2026pqk,
  title   = {Financial Time Series Forecasting via Projected Quantum Kernels:
             An Empirical Evaluation on {Odra 5} Quantum Computer},
  author  = {Olik, Jakub and Ciapa, Grzegorz and Kucharski, Mateusz A. and Idzikowski, Rados{\l}aw},
  journal = {AI},
  year    = {2026},
  note    = {Under review, manuscript ai-4680325}
}
```

## Authors

- **Jakub Olik** and **Grzegorz Ciapa** (equal contribution), Faculty of Fundamental Problems of Technology, Wrocław University of Science and Technology
- **Mateusz A. Kucharski** and **Radosław Idzikowski** (corresponding authors), Department of Control and Quantum Computing, Wrocław University of Science and Technology

Quantum computations were performed on the Odra 5 quantum computer at Wrocław University of Science and Technology.
