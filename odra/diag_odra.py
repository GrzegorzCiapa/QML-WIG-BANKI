"""Quick Odra 5 connection check: 1 Bell circuit, 100 shots, status printed every 5 s.
Run from the folder with token.env:  python diag_odra.py
Connects exactly as Test_polaczenia/test-fast.ipynb did."""
import os, sys, time, socket, platform
from importlib.metadata import version, PackageNotFoundError
from dotenv import load_dotenv
from qiskit import QuantumCircuit, transpile
from iqm.qiskit_iqm import IQMProvider

print(f"python {sys.version.split()[0]} | {platform.system()} | host {socket.gethostname()}")
for pkg in ("qiskit", "qiskit-iqm", "iqm-client"):
    try:
        print(f"{pkg}: {version(pkg)}")
    except PackageNotFoundError:
        print(f"{pkg}: not installed")

here = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(here, "token.env"))
print("token.env variables found:", [k for k in ("IQM_TOKEN", "TOKEN", "SERVER") if os.getenv(k)])
if os.getenv("TOKEN") and not os.getenv("IQM_TOKEN"):
    os.environ["IQM_TOKEN"] = os.getenv("TOKEN")
print("server:", os.getenv("SERVER"))

backend = IQMProvider(os.getenv("SERVER")).get_backend()
print("backend:", backend.name)

old_id = "01a291ba-e447-7a31-8974-b106d9c97951"   # first job sent from odra_revision_runs.py
try:
    print(f"status of earlier job {old_id}:", backend.retrieve_job(old_id).status())
except Exception as e:
    print(f"could not read earlier job {old_id}: {type(e).__name__}: {e}")

bell = QuantumCircuit(2)
bell.h(0); bell.cx(0, 1); bell.measure_all()
job = backend.run([transpile(bell, backend=backend, optimization_level=3)], shots=100)
print("submitted test job:", job.job_id())
t0 = time.time()
while time.time() - t0 < 180:
    try:
        st = job.status()
    except Exception as e:
        st = f"{type(e).__name__}: {e}"
    print(f"  {time.time() - t0:5.0f}s  status: {st}", flush=True)
    if str(st).upper().endswith(("DONE", "ERROR", "CANCELLED", "FAILED")):
        break
    time.sleep(5)
try:
    print("counts:", job.result().get_counts())
except Exception as e:
    print(f"no result yet: {type(e).__name__}: {e}")
