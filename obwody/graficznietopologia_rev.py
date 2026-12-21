import os
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.transpiler import CouplingMap

# ==========================================
# 0. ŚCIEŻKI ZAPISU WZGLĘDEM SKRYPTU
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def sp(*parts):
    return os.path.join(SCRIPT_DIR, *parts)

# ==========================================
# 1. KONFIGURACJA Z TWOJEGO EKSPERYMENTU
# ==========================================
NUM_QUBITS = 5
HUB_QUBIT = 3
OPTIMAL_WEIGHTS = [0.10, 0.88, 0.26, 1.00, 0.98]

FEATURES_MAP = [
    'pbv_pko', 'wig20 Volatility',
    'pbv_peo', '10Y Bond Yield',
    'pbv_san', 'wig20',
    'pbv_ing', 'wibor_3m',
    'pbv_mbk', 'eurpln'
]

# ==========================================
# 2. UNIWERSALNA FUNKCJA BUDUJĄCA OBWÓD
# ==========================================
def build_base_ansatz(x, num_qubits=5, topology="star", hub_qubit=3, add_barriers=False):
    """
    Buduje obwód kwantowy (Quantum Feature Map) dla podanej topologii.
    
    Parametry:
      x            : wektor 10 wartości (lub obiektów Parameter)
      num_qubits   : liczba kubitów (domyślnie 5)
      topology     : 'star' (gwiazda pod Odrę 5) lub 'ring' (pierścień)
      hub_qubit    : indeks kubitu centralnego dla topologii 'star' (domyślnie 3)
      add_barriers : czy dodać bariery wizualne oddzielające warstwy (przydatne na wykresach)
    """
    qc = QuantumCircuit(num_qubits)

    # 1. Warstwa gęstego kodowania kątowego (Dense Angle Encoding: Ry, Rz)
    for i in range(num_qubits):
        qc.ry(x[2 * i], i)
        qc.rz(x[2 * i + 1], i)

    if add_barriers:
        qc.barrier()

    # 2. Warstwa splątująca (Entangling Layer)
    topology = topology.lower()
    if topology == "star":
        # Topologia gwiazdy: kubit centralny (hub_qubit) splątany z pozostałymi
        for i in range(num_qubits):
            if i != hub_qubit:
                qc.cx(hub_qubit, i)

    elif topology == "ring":
        # Topologia pierścienia: 0->1, 1->2, 2->3, 3->4, 4->0
        for i in range(num_qubits):
            qc.cx(i, (i + 1) % num_qubits)

    else:
        raise ValueError(f"Nieznana topologia: '{topology}'. Wybierz 'star' lub 'ring'.")

    if add_barriers:
        qc.barrier()

    return qc


def add_pauli_measurement_layer(qc_base, pauli_basis='Z'):
    """
    Dodaje na końcu obwodu rotacje bazowe pod pomiar obserwabli Pauliego (X, Y lub Z)
    na wszystkich kubitach oraz pomiar klasyczny.
    """
    qc = qc_base.copy()
    num_qubits = qc.num_qubits
    pauli_basis = pauli_basis.upper()

    if pauli_basis == 'X':
        for q in range(num_qubits):
            qc.h(q)
    elif pauli_basis == 'Y':
        for q in range(num_qubits):
            qc.sdg(q)
            qc.h(q)
    elif pauli_basis == 'Z':
        pass
    else:
        raise ValueError("Baza Pauliego musi być jedną z: 'X', 'Y', 'Z'.")

    qc.measure_all()
    return qc


# ==========================================
# 3. GENEROWANIE OBWODÓW SYMBOLICZNYCH (DO PUBLIKACJI)
# ==========================================
# Tworzymy parametry z nazwami cech (np. θ_0(pbv_pko)), żeby schematy były czytelne w artykule
# Revision: clean mathematical labels (reviewer 2, minor comment 5). theta_{2i} -> bank P/BV (Ry), theta_{2i+1} -> macro factor (Rz).
SUB = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")
symbolic_params = [Parameter("θ" + str(i).translate(SUB)) for i in range(2 * NUM_QUBITS)]

qc_star_sym = build_base_ansatz(
    symbolic_params, num_qubits=NUM_QUBITS, topology="star", hub_qubit=HUB_QUBIT, add_barriers=True
)
qc_ring_sym = build_base_ansatz(
    symbolic_params, num_qubits=NUM_QUBITS, topology="ring", add_barriers=True
)

print("\n================ TOPOLOGIA GWIAZDY (STAR, HUB = q3) ================")
print(qc_star_sym.draw(output="text"))

print("\n================ TOPOLOGIA PIERŚCIENIA (RING) ================")
print(qc_ring_sym.draw(output="text"))


# ==========================================
# 4. PORÓWNANIE TRANSPILACJI NA FIZYCZNĄ TOPOLOGIĘ ODRY 5
# ==========================================
# Natywna mapa połączeń 5-kubitowego procesora IQM Odra 5 (gwiazda z kubitem centralnym 3)
odra_edges = []
for i in range(NUM_QUBITS):
    if i != HUB_QUBIT:
        odra_edges.extend([[HUB_QUBIT, i], [i, HUB_QUBIT]])
odra_coupling_map = CouplingMap(couplinglist=odra_edges)

# Przykładowy wektor numeryczny przeskalowany przez OPTIMAL_WEIGHTS
np.random.seed(42)
sample_x_base = np.random.uniform(0, 2 * np.pi, size=10)
multipliers = np.repeat(OPTIMAL_WEIGHTS, 2)
sample_x_opt = sample_x_base * multipliers

qc_star_num = build_base_ansatz(sample_x_opt, NUM_QUBITS, topology="star", hub_qubit=HUB_QUBIT)
qc_ring_num = build_base_ansatz(sample_x_opt, NUM_QUBITS, topology="ring")

t_star = transpile(qc_star_num, coupling_map=odra_coupling_map, basis_gates=['r', 'cz'], optimization_level=3, seed_transpiler=42)
t_ring = transpile(qc_ring_num, coupling_map=odra_coupling_map, basis_gates=['r', 'cz'], optimization_level=3, seed_transpiler=42)

print("\n================ BENCHMARK TRANSPILACJI POD ODRĘ 5 ================")
for name, orig, transp in [("Gwiazda (Star)", qc_star_num, t_star), ("Pierścień (Ring)", qc_ring_num, t_ring)]:
    orig_2q = orig.num_nonlocal_gates()
    transp_2q = transp.num_nonlocal_gates()
    print(f"Topologia: {name:16s} | Bramki 2Q przed: {orig_2q:2d} | Bramki 2Q po transpilacji: {transp_2q:2d} | Głębokość po: {transp.depth():2d}")


# ==========================================
# 5. ZAPIS WYKRESÓW (PNG + PDF DO ARTYKUŁU)
# ==========================================
print("\n>>> Generowanie i zapisywanie schematów obwodów...")

# Styl wykresów Qiskit
plot_style = {"backgroundcolor": "#FFFFFF", "fontsize": 11, "subfontsize": 9}

# 1. Osobny wykres dla topologii gwiazdy
fig_star = qc_star_sym.draw(output="mpl", style=plot_style, fold=-1)
# fig_star.suptitle(f"Star Topology Quantum Feature Map (Hub = q_{HUB_QUBIT})", fontweight="bold", fontsize=13, y=1.02)
fig_star.savefig(sp("circuit_star_topology.png"), dpi=300, bbox_inches="tight")
fig_star.savefig(sp("circuit_star_topology.pdf"), bbox_inches="tight")
plt.close(fig_star)

# 2. Osobny wykres dla topologii pierścienia
fig_ring = qc_ring_sym.draw(output="mpl", style=plot_style, fold=-1)
# fig_ring.suptitle("Ring Topology Quantum Feature Map", fontweight="bold", fontsize=13, y=1.02)
fig_ring.savefig(sp("circuit_ring_topology.png"), dpi=300, bbox_inches="tight")
fig_ring.savefig(sp("circuit_ring_topology.pdf"), bbox_inches="tight")
plt.close(fig_ring)

# 3. Wspólny wykres porównawczy (obok siebie: (a) Star vs (b) Ring)
fig_comp, axes = plt.subplots(1, 2, figsize=(16, 5))
qc_star_sym.draw(output="mpl", ax=axes[0], style=plot_style, fold=-1)
axes[0].set_title(f"(a) Star Topology (Native to IQM Odra 5, Hub = q_{HUB_QUBIT})", fontweight="bold", fontsize=12)

qc_ring_sym.draw(output="mpl", ax=axes[1], style=plot_style, fold=-1)
axes[1].set_title("(b) Ring Topology (Circular Entanglement)", fontweight="bold", fontsize=12)

plt.tight_layout()
fig_comp.savefig(sp("circuits_comparison_star_vs_ring.png"), dpi=300, bbox_inches="tight")
fig_comp.savefig(sp("circuits_comparison_star_vs_ring.pdf"), bbox_inches="tight")
plt.close(fig_comp)

print(f">>> Zapisano pliki w folderze: {SCRIPT_DIR}")
print("    - circuit_star_topology.png / .pdf")
print("    - circuit_ring_topology.png / .pdf")
print("    - circuits_comparison_star_vs_ring.png / .pdf")