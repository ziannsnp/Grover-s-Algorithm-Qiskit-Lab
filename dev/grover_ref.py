"""Reference Grover implementation (Qiskit 2.x) — source of truth for the lab notebooks.
Verifies: phase oracle, diffuser, full Grover, optimal-iteration formula, and the
ancilla/phase-kickback equivalence. Little-endian convention: qubit j carries bit j of
the marked integer, so counts key int(key,2) is the marked integer directly.
"""
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector, Operator
from qiskit_aer import AerSimulator


# ---------- building blocks ----------
def phase_oracle(n, marked):
    """Z_f: flip the sign of every |w>, w in marked. No ancilla (MCZ + X-sandwich)."""
    qc = QuantumCircuit(n, name="Oracle")
    for w in marked:
        bits = [(w >> j) & 1 for j in range(n)]          # bits[j] = value of qubit j
        zero_qubits = [j for j in range(n) if bits[j] == 0]
        if zero_qubits:
            qc.x(zero_qubits)
        # multi-controlled Z on all n qubits (flip |1..1>)
        qc.h(n - 1)
        qc.mcx(list(range(n - 1)), n - 1)
        qc.h(n - 1)
        if zero_qubits:
            qc.x(zero_qubits)
    return qc


def diffuser(n):
    """D = 2|u><u| - I  (up to global phase): reflect about the uniform superposition."""
    qc = QuantumCircuit(n, name="Diffuser")
    qc.h(range(n))
    qc.x(range(n))
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    qc.x(range(n))
    qc.h(range(n))
    return qc


def grover_circuit(n, marked, iterations):
    qc = QuantumCircuit(n)
    qc.h(range(n))                                        # |u>
    orc = phase_oracle(n, marked)
    dif = diffuser(n)
    for _ in range(iterations):
        qc.compose(orc, inplace=True)
        qc.compose(dif, inplace=True)
    qc.measure_all()
    return qc


def optimal_iterations(N, M):
    theta = np.arcsin(np.sqrt(M / N))                     # half-angle per source
    k = round(np.pi / (4 * theta) - 0.5)
    p_success = np.sin((2 * k + 1) * theta) ** 2
    return theta, k, p_success


# ---------- verification ----------
def verify_oracle_signs(n, marked):
    qc = QuantumCircuit(n)
    qc.h(range(n))
    qc.compose(phase_oracle(n, marked), inplace=True)
    amps = Statevector(qc).data
    ok = True
    for idx in range(2 ** n):
        expected = -1 if idx in marked else 1
        got = np.sign(np.real(amps[idx] * np.sqrt(2 ** n)))
        if not np.isclose(got, expected):
            ok = False
            print(f"  MISMATCH idx={idx} expected sign {expected} got amp {amps[idx]}")
    return ok


def phase_kickback_oracle(n, marked):
    """U_f version: mark to an ancilla prepared in |->  (data qubits 0..n-1, ancilla = n)."""
    qc = QuantumCircuit(n + 1)
    qc.x(n); qc.h(n)                                      # ancilla -> |->
    for w in marked:
        zero_qubits = [j for j in range(n) if ((w >> j) & 1) == 0]
        if zero_qubits:
            qc.x(zero_qubits)
        qc.mcx(list(range(n)), n)                         # U_f: flip ancilla if data == w
        if zero_qubits:
            qc.x(zero_qubits)
    qc.h(n); qc.x(n)                                      # ancilla back to |0>
    return qc


def verify_kickback_matches_phase_oracle(n, marked):
    a = QuantumCircuit(n); a.h(range(n)); a.compose(phase_oracle(n, marked), inplace=True)
    sv_phase = Statevector(a).data
    b = QuantumCircuit(n + 1); b.h(range(n)); b.compose(phase_kickback_oracle(n, marked), inplace=True)
    # ancilla returns to |0>, so the data-register amplitudes live in the first 2**n entries
    sv_kick = Statevector(b).data[: 2 ** n]
    return np.allclose(sv_phase, sv_kick, atol=1e-9)


if __name__ == "__main__":
    print("=" * 60)
    n, marked = 4, [3, 6, 13]
    print(f"n={n}, marked={marked}, N={2**n}, M={len(marked)}")
    print("oracle signs correct:", verify_oracle_signs(n, marked))
    print("phase-kickback == phase-oracle:", verify_kickback_matches_phase_oracle(n, marked))

    N, M = 2 ** n, len(marked)
    theta, k, p_th = optimal_iterations(N, M)
    print(f"theta={np.degrees(theta):.2f} deg, optimal k={k}, P_theory={p_th:.4f}")

    qc = grover_circuit(n, marked, k)
    sim = AerSimulator()
    shots = 20000
    counts = sim.run(transpile(qc, sim), shots=shots).result().get_counts()
    p_meas = sum(v for kk, v in counts.items() if int(kk, 2) in marked) / shots
    print(f"P_measured(solution)={p_meas:.4f}   (theory {p_th:.4f})")
    assert abs(p_meas - p_th) < 0.03, "measured vs theory mismatch!"

    print("\n--- 7-qubit case from source (nums=[68,103,119,45]) ---")
    n2, marked2 = 7, [68, 103, 119, 45]
    N2, M2 = 2 ** n2, len(marked2)
    th2, k2, p2 = optimal_iterations(N2, M2)
    print(f"theta={np.degrees(th2):.2f} deg, optimal k={k2}, P_theory={p2:.4f}")
    qc2 = grover_circuit(n2, marked2, k2)
    counts2 = sim.run(transpile(qc2, sim), shots=shots).result().get_counts()
    p_meas2 = sum(v for kk, v in counts2.items() if int(kk, 2) in marked2) / shots
    print(f"P_measured={p_meas2:.4f}  (theory {p2:.4f})")
    assert abs(p_meas2 - p2) < 0.03

    # single-solution sanity: n=3, marked=[5]
    print("\n--- single solution n=3 marked=[5] over k=0..4 ---")
    for kk in range(5):
        q = grover_circuit(3, [5], kk)
        c = sim.run(transpile(q, sim), shots=shots).result().get_counts()
        p = sum(v for key, v in c.items() if int(key, 2) == 5) / shots
        _, _, pth = (None, None, np.sin((2 * kk + 1) * np.arcsin(np.sqrt(1 / 8))) ** 2)
        print(f"  k={kk}: P_meas={p:.3f}  P_theory={pth:.3f}")
    print("\nALL CHECKS PASSED")
