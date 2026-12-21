"""
Odra 5 runs requested by the reviewers (manuscript ai-4680325).

Run by the authors on the physical QPU. Two experiments, both on the 198 weeks of the
validation period (same angles, same weights, same split as the published runs):

  A) "0CZ"   - product-state circuit (no entangling layer), reviewer 2 comment 4.
  B) "STAR3B" - the published star circuit, but read out with simultaneous measurement of
               all 5 qubits in 3 global bases (X^5, Y^5, Z^5), reviewer 2 comment 6.
               Compare with the existing 15-circuit runs to quantify readout crosstalk.

Both use 3 circuits per week (594 circuits per run, 12 batches of 50), i.e. one fifth of the
circuit executions of one published run.

Output files (same 198 x 15 layout as qpu_phi_VALIDATION_run_*.csv:
columns 0-4 = <X_q0..q4>, 5-9 = <Y_q0..q4>, 10-14 = <Z_q0..q4>):
  qpu_phi_0CZ_run_{k}.csv
  qpu_phi_STAR3B_run_{k}.csv
  raw counts: counts_{EXP}_run_{k}.json  (needed for exact shot subsampling later)

Usage (from this folder, with token.env, dataset_final.csv, split_config.json next to it):
  python odra_revision_runs.py --exp 0CZ --runs 3
  python odra_revision_runs.py --exp STAR3B --runs 3
  python odra_revision_runs.py --exp 0CZ --runs 1 --dry      # same circuits on the local Aer simulator, no QPU;
                                                             # writes aer_phi_* / aer_counts_* files

Then copy the produced CSV files to analiza/data/ and re-run revision_analyses.py:
the results appear in table_odra_new.csv, table_odra_new_summary.csv and odra_new_reference.json.
"""
import os, json, time, argparse
import numpy as np
import pandas as pd
from qiskit import QuantumCircuit, transpile

HERE = os.path.dirname(os.path.abspath(__file__))
sp = lambda *p: os.path.join(HERE, *p)

ap = argparse.ArgumentParser()
ap.add_argument("--exp", choices=["0CZ", "STAR3B"], required=True)
ap.add_argument("--runs", type=int, default=3)
ap.add_argument("--shots", type=int, default=4000)
ap.add_argument("--batch", type=int, default=50)
ap.add_argument("--dry", action="store_true",
                help="run the same circuits on the local Aer simulator instead of the QPU; "
                     "outputs are named aer_phi_* / aer_counts_*, so they never replace or mask a hardware run")
args = ap.parse_args()

W = 52
HUB = 3
OPT_W = [0.10, 0.88, 0.26, 1.00, 0.98]
FEATURES_MAP = ['pbv_pko', 'zmiennosc', 'pbv_peo', 'rentownosc_10y', 'pbv_san', 'wig20',
                'pbv_ing', 'wibor_3m', 'pbv_mbk', 'eurpln']

with open(sp("split_config.json")) as f:
    SPLIT_IDX = json.load(f)["split_idx"]
df = pd.read_csv(sp("dataset_final.csv"), index_col=0, parse_dates=True).sort_index()
X_raw = df[FEATURES_MAP].values
valid = list(range(W, len(X_raw)))
Xq = []
for t in valid:  # identical to the published pipeline: causal min-max to [0, 2pi], clipped to [0, 2pi]
    past = X_raw[t - W:t]
    mn, mx = past.min(0), past.max(0)
    rg = np.where(mx - mn == 0, 1e-8, mx - mn)
    Xq.append(np.clip((X_raw[t] - mn) / rg * 2 * np.pi, 0, 2 * np.pi))
Xq = np.array(Xq) * np.repeat(OPT_W, 2)
v0 = next(i for i, t in enumerate(valid) if t >= SPLIT_IDX)
Xq = Xq[v0:]
print(f">>> validation weeks: {len(Xq)} (expected 198), experiment {args.exp}")


def base_circuit(x, entangle):
    qc = QuantumCircuit(5)
    for i in range(5):
        qc.ry(x[2 * i], i)
        qc.rz(x[2 * i + 1], i)
    if entangle:
        for i in range(5):
            if i != HUB:
                qc.cx(HUB, i)
    return qc


def with_basis(qc, basis):
    c = qc.copy()
    for q in range(5):
        if basis == "X":
            c.h(q)
        elif basis == "Y":
            c.sdg(q); c.h(q)
    c.measure_all()
    return c


entangle = args.exp == "STAR3B"
circuits = [with_basis(base_circuit(x, entangle), b) for x in Xq for b in "XYZ"]
print(f">>> circuits per run: {len(circuits)}")

if args.dry:
    from qiskit_aer import AerSimulator
    backend = AerSimulator()
else:
    from iqm.qiskit_iqm import IQMProvider
    from dotenv import load_dotenv
    load_dotenv(sp("token.env"))
    # connect exactly as in Test_polaczenia/test-fast.ipynb (IQM_TOKEN read by the IQM client itself)
    if os.getenv("TOKEN") and not os.getenv("IQM_TOKEN"):
        os.environ["IQM_TOKEN"] = os.getenv("TOKEN")
    provider = IQMProvider(os.getenv("SERVER"))
    backend = provider.get_backend()
    print(f">>> backend: {backend.name}")

tc = transpile(circuits, backend=backend, optimization_level=3, seed_transpiler=42)
n2q = [c.num_nonlocal_gates() for c in tc[:3]]
print(f">>> two-qubit gates in first circuits after transpilation: {n2q}")


def run_with_retry(batch, shots, label):
    """Submit once and keep waiting for the SAME job; resubmit only if the job itself failed.
    (A client-side timeout while the job waits in the Odra queue must not create duplicate jobs.)"""
    delay = 30
    job = None
    while True:
        try:
            if job is None:
                job = backend.run(batch, shots=shots)
                try:
                    jid = job.job_id()
                except Exception:
                    jid = "?"
                print(f"   {label}: submitted job {jid}, waiting for result...", flush=True)
            return job.result()
        except KeyboardInterrupt:
            raise
        except Exception as e:
            status = None
            if job is not None:
                try:
                    status = str(job.status())
                except Exception:
                    pass
            failed = status is not None and any(k in status.upper() for k in ("ERROR", "FAIL", "CANCEL", "ABORT"))
            print(f"[RETRY] {label}: {type(e).__name__}: {e}; job status: {status}; "
                  f"{'resubmitting' if failed or job is None else 'still waiting for the same job'} in {delay}s", flush=True)
            if failed:
                job = None
            time.sleep(delay); delay = min(2 * delay, 300)


def expvals(counts):
    tot = sum(counts.values())
    e = np.zeros(5)
    for bs, c in counts.items():
        bits = bs.replace(" ", "")[::-1]
        for q in range(5):
            e[q] += (1 if bits[q] == "0" else -1) * c
    return e / tot


PREFIX = "aer_" if args.dry else ""  # simulator outputs must never be mistaken for hardware results
for run in range(1, args.runs + 1):
    out = sp(f"{PREFIX or 'qpu_'}phi_{args.exp}_run_{run}.csv")
    if os.path.exists(out):
        print(f"[CACHE] {out} exists, skipping"); continue
    all_counts = []
    nb = (len(tc) - 1) // args.batch + 1
    t0 = time.time()
    for i in range(0, len(tc), args.batch):
        res = run_with_retry(tc[i:i + args.batch], args.shots, f"run {run}, batch {i // args.batch + 1}/{nb}")
        all_counts += [res.get_counts(j) for j in range(len(tc[i:i + args.batch]))]
        print(f"   batch {i // args.batch + 1}/{nb} ok ({time.time() - t0:.0f}s)", flush=True)
    Phi = np.zeros((len(Xq), 15))
    for w in range(len(Xq)):
        for b_i in range(3):
            Phi[w, b_i * 5:(b_i + 1) * 5] = expvals(all_counts[3 * w + b_i])
    pd.DataFrame(Phi).to_csv(out)
    with open(sp(f"{PREFIX}counts_{args.exp}_run_{run}.json"), "w") as f:
        json.dump(all_counts, f)
    print(f">>> saved {out}")
print(">>> done")
