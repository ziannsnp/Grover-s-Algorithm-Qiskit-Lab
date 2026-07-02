"""Builds Grover_Lab_Student.ipynb and Grover_Lab_Solution.ipynb from one shared
cell list, so the two versions can never drift apart. Exercise cells carry both a
`sol` (full answer) and a `stu` (blanked TODO) body; every other cell is identical
in both notebooks. All code is copied from the verified grover_ref.py.
"""
import json, os, copy

OUT_DIR = os.environ["OUT_DIR"]

# Each cell: ("md", text) | ("code", text) | ("ex", solution_text, student_text)
CELLS = []
def md(t):  CELLS.append(("md", t))
def code(t): CELLS.append(("code", t))
def ex(sol, stu): CELLS.append(("ex", sol, stu))

# ============================================================ 0. TITLE
md(r"""# Grover's Algorithm — A Qiskit Hands-On Lab

**Workshop lab · ~60 minutes · Qiskit 1.2+ / 2.x**

Grover's algorithm finds a "needle in a haystack": given a black box (an **oracle**)
that can *recognise* a correct answer, it locates one of the $M$ correct answers
among $N = 2^n$ candidates using only about $\frac{\pi}{4}\sqrt{N/M}$ queries — a
**quadratic speed-up** over the $O(N)$ queries any classical search needs.

### What you will build today
| # | Ingredient | You implement |
|---|------------|---------------|
| 1 | **Oracle** $Z_f$ — flips the *phase* of every solution | `phase_oracle` |
| 2 | **Diffuser** $D$ — reflects about the average ("inversion about the mean") | `diffuser` |
| 3 | **Grover iteration** $G = D\,Z_f$ — one rotation toward the solutions | `grover_circuit` |
| 4 | **Optimal repetitions** $k \approx \frac{\pi}{4\theta}-\frac12$ | `optimal_iterations` |

Then we **run** it on the Aer simulator, watch the success probability shoot up,
and *see* amplitude amplification as a rotation in a 2-D plane.

> **Prerequisite:** you can already build a small `QuantumCircuit`, apply `h`/`x`/`cx`,
> and read a measurement histogram. We spend the whole hour on Grover itself.

### Agenda (60 min)
1. The search problem & the geometric idea — *7 min*
2. Warm-up: the uniform superposition — *3 min*
3. **Exercise 1 — the oracle** (+ phase kickback) — *15 min*
4. **Exercise 2 — the diffuser** — *12 min*
5. **Exercise 3 — assemble Grover** — *3 min*
6. **Exercise 4 — how many iterations?** — *7 min*
7. Run it & read the histogram — *5 min*
8. Visualise amplitude amplification — *5 min*
9. Challenge: build your own oracle — *buffer*
""")

# ============================================================ SETUP
code(r"""# >>> Google Colab users: run me FIRST (installs Qiskit). On a local Jupyter I do nothing. <<<
try:
    import google.colab  # noqa: F401  -- this import only succeeds on Colab
    !pip install -q "qiskit>=1.2" qiskit-aer pylatexenc
    print("Qiskit installed for Colab. Now run the setup cell below.")
except ImportError:
    pass  # local Jupyter: create your environment via the README instead
""")

# ============================================================ SETUP (imports)
code(r"""# --- setup (run me first) ---------------------------------------------------
# If Qiskit is not installed yet, uncomment the next line:
# !pip install "qiskit>=1.2" qiskit-aer matplotlib pylatexenc

%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram

sim = AerSimulator()

def run_counts(qc, shots=20000):
    "Transpile + run on the Aer simulator; return the counts dict {bitstring: freq}."
    return sim.run(transpile(qc, sim), shots=shots).result().get_counts()

def amplitudes(qc):
    "Statevector amplitudes of a measurement-free circuit, as a NumPy array."
    return Statevector(qc.remove_final_measurements(inplace=False)).data

print("Qiskit ready. Backend:", sim.name)""")

# ============================================================ 1. PROBLEM
md(r"""## 1 · The search problem

We are given a function
$$
f:\{0,1\}^n \to \{0,1\},\qquad
f(x)=\begin{cases}1 & x \text{ is a solution}\\[2pt] 0 & \text{otherwise.}\end{cases}
$$
We can *evaluate* $f$ (via a quantum **oracle**) but we have **no other structure** to
exploit. There are $N = 2^n$ candidates and $M$ solutions.

* **Classical:** with no structure you must try inputs one by one — $O(N)$ queries.
* **Grover:** $O(\sqrt{N/M})$ queries. For $n=20$ that is ~1000 vs ~1,000,000.

### The geometric picture (keep this in your head all lab)
Split the candidates into the "good" set $A_1$ (solutions) and the "bad" set $A_0$.
Everything lives in the 2-D plane spanned by the two uniform states
$|A_0\rangle$ and $|A_1\rangle$. The starting uniform superposition $|u\rangle$ makes
a small angle $\theta$ with the "bad" axis, where
$$
\theta=\arcsin\!\sqrt{\tfrac{M}{N}}.
$$
**Each Grover iteration rotates the state by $2\theta$ toward $|A_1\rangle$.**
Do it the right number of times and the state lands (almost) exactly on the solution
axis — so a measurement returns a solution with high probability.

*(The schematic below shows this: start at $|u\rangle$, an angle $\theta$ above the "no" axis
$|A_0\rangle$; each Grover step $G$ swings you $+2\theta$ toward the "yes" axis $|A_1\rangle$.)*""")

code(r"""# The geometric picture (run to display). State lives in the plane spanned by |A0> and |A1>.
_th = np.deg2rad(26)
fig, ax = plt.subplots(figsize=(4.6, 3.6)); ax.set_aspect("equal"); ax.axis("off")
ax.annotate("", xy=(1.15, 0), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="gray"))
ax.annotate("", xy=(0, 1.15), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="gray"))
ax.text(1.17, 0, "|A0>  (no)", va="center", fontsize=10, color="gray")
ax.text(0, 1.19, "|A1>  (yes)", ha="center", fontsize=10, color="gray")
ax.annotate("", xy=(np.cos(_th), np.sin(_th)), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="steelblue", lw=2.2))
ax.text(np.cos(_th) + 0.03, np.sin(_th), r"$|u\rangle$", color="steelblue", fontsize=13)
ax.annotate("", xy=(np.cos(3*_th), np.sin(3*_th)), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="crimson", lw=2.2, linestyle="--"))
ax.text(np.cos(3*_th) - 0.02, np.sin(3*_th) + 0.05, r"$G|u\rangle$", color="crimson", fontsize=13)
_a = np.linspace(0, _th, 30);      ax.plot(0.32*np.cos(_a), 0.32*np.sin(_a), color="steelblue", lw=1)
ax.text(0.37, 0.06, r"$\theta$", color="steelblue", fontsize=12)
_a2 = np.linspace(_th, 3*_th, 40); ax.plot(0.62*np.cos(_a2), 0.62*np.sin(_a2), color="dimgray", lw=1.2)
ax.text(0.30, 0.52, r"$+2\theta$ per $G$", color="dimgray", fontsize=10)
ax.set_xlim(-0.1, 1.5); ax.set_ylim(-0.1, 1.35)
ax.set_title("One Grover step = rotate by 2θ toward the solutions", fontsize=10)
plt.show()""")

code(r"""# A tiny classical contrast: to be *sure*, you may need to probe all N inputs.
def classical_search(f, N):
    queries = 0
    for x in range(N):
        queries += 1
        if f(x):
            return x, queries
    return None, queries

N = 2**4
marked = [3, 6, 13]                 # our running example: n=4, three solutions
f = lambda x: x in marked
sol, q = classical_search(f, N)
print(f"Classical: found {sol} after {q} queries (worst case = {N}).")
print(f"Grover target: about (pi/4)*sqrt(N/M) = {np.pi/4*np.sqrt(N/len(marked)):.1f} iterations.")""")

# ============================================================ 2. SUPERPOSITION
md(r"""## 2 · Warm-up — the uniform superposition $|u\rangle$

Grover starts from the equal superposition of **all** candidates:
$$
|u\rangle = H^{\otimes n}\,|0\rangle^{\otimes n}
          = \frac{1}{\sqrt{N}}\sum_{x=0}^{N-1}|x\rangle .
$$
Measuring here is just random guessing — every outcome has probability $1/N$.

> **Convention (important!).** Qiskit is *little-endian*: qubit $j$ carries bit $j$ of
> an integer, so the basis state of integer $w$ has qubit $j$ equal to `(w >> j) & 1`.
> A counts key like `'1101'` is read as $q_3q_2q_1q_0$, and `int('1101', 2)` is exactly
> the integer it represents. We use this everywhere below.""")

code(r"""n = 4
qc = QuantumCircuit(n)
qc.h(range(n))          # |u>
qc.measure_all()
counts = run_counts(qc, shots=8000)
plot_histogram(counts, figsize=(11, 3), title="Uniform superposition: every state ~1/16")
plt.show()""")

# ============================================================ 3. ORACLE
md(r"""## 3 · Exercise 1 — the oracle $Z_f$

The oracle marks solutions by **flipping their phase** (sign of the amplitude):
$$
Z_f\,|x\rangle = (-1)^{f(x)}\,|x\rangle
\quad\Longrightarrow\quad
Z_f|A_0\rangle = |A_0\rangle,\;\; Z_f|A_1\rangle = -|A_1\rangle .
$$
Geometrically this is a **reflection about the "bad" axis** $|A_0\rangle$.

### How to flip the phase of one basis state $|w\rangle$
A multi-controlled-$Z$ (MCZ) flips the sign of $|11\dots1\rangle$ only. To target an
*arbitrary* $|w\rangle$, sandwich it with $X$ gates ("open" the controls that should be 0):

1. apply $X$ to every qubit $j$ where bit $j$ of $w$ is **0** → now $|w\rangle$ looks like $|11\dots1\rangle$;
2. apply MCZ on all $n$ qubits → flips that state's sign;
3. undo the $X$ gates.

Build MCZ from `mcx` (multi-controlled-X) with an $H$ on the target:
`qc.h(n-1); qc.mcx(range(n-1), n-1); qc.h(n-1)`  (since $H X H = Z$).""")

ex(
r'''def phase_oracle(n, marked):
    "Z_f: flip the sign of every |w> with w in `marked`. No ancilla needed."
    qc = QuantumCircuit(n, name="Oracle")
    for w in marked:
        zero_qubits = [j for j in range(n) if ((w >> j) & 1) == 0]
        if zero_qubits:
            qc.x(zero_qubits)                 # 1. open the zero-controls
        qc.h(n - 1)                           # 2. MCZ = H . MCX . H
        qc.mcx(list(range(n - 1)), n - 1)
        qc.h(n - 1)
        if zero_qubits:
            qc.x(zero_qubits)                 # 3. uncompute
        qc.barrier()                          # 4. separate each marked block so the drawing reads clearly
    return qc

phase_oracle(4, [3, 6, 13]).draw("mpl");''',
r'''def phase_oracle(n, marked):
    "Z_f: flip the sign of every |w> with w in `marked`. No ancilla needed."
    qc = QuantumCircuit(n, name="Oracle")
    for w in marked:
        # --- TODO (Exercise 1) ---------------------------------------------
        # 1. zero_qubits = qubits j where bit j of w is 0  ->  ((w >> j) & 1) == 0
        # 2. apply X to those qubits so |w> becomes |11...1>
        # 3. apply MCZ on all n qubits:  qc.h(n-1); qc.mcx(range(n-1), n-1); qc.h(n-1)
        # 4. undo the X gates from step 2
        # 5. (optional) qc.barrier() at the end so each marked block is easy to read
        raise NotImplementedError("Implement the phase oracle")
        # --- END TODO ------------------------------------------------------
    return qc

phase_oracle(4, [3, 6, 13]).draw("mpl");''')

code(r"""# Check: apply the oracle to |u> and look at the (real) amplitudes.
# Solutions should turn NEGATIVE; everything else stays positive.
n, marked = 4, [3, 6, 13]
qc = QuantumCircuit(n); qc.h(range(n))
qc.compose(phase_oracle(n, marked), inplace=True)
amps = np.real(amplitudes(qc)) * np.sqrt(2**n)      # rescale so |u| entries are +/-1

colors = ["crimson" if i in marked else "steelblue" for i in range(2**n)]
plt.figure(figsize=(11, 3))
plt.bar(range(2**n), amps, color=colors)
plt.axhline(0, color="k", lw=0.8)
plt.xticks(range(2**n)); plt.ylabel(r"amplitude $\times\sqrt{N}$")
plt.title("After the oracle: solutions (red) have negative amplitude"); plt.show()

assert all(amps[i] < 0 for i in marked) and all(amps[i] > 0 for i in range(2**n) if i not in marked), \
    "Oracle did not flip exactly the marked states — check your X-sandwich / MCZ."
print("Oracle OK — marked states", marked, "were phase-flipped.")""")

md(r"""### Where does the phase flip come from? — *phase kickback*

Often an oracle is given as a **Boolean** unitary $U_f$ acting on an extra *ancilla* qubit:
$$
U_f\,|x\rangle|a\rangle = |x\rangle\,|a \oplus f(x)\rangle .
$$
Prepare the ancilla in $|-\rangle = \tfrac{1}{\sqrt2}(|0\rangle-|1\rangle)$ and the flip
"kicks back" onto $x$ as a phase — turning $U_f$ into exactly the $Z_f$ we want:
$$
U_f\,|x\rangle|-\rangle
 = \tfrac{1}{\sqrt2}\big(|x\rangle|f(x)\rangle - |x\rangle|1\oplus f(x)\rangle\big)
 = (-1)^{f(x)}|x\rangle\,|-\rangle .
$$
Here $U_f$ is a multi-controlled-$X$ onto the ancilla (same X-sandwich trick to select $w$).
The exercise below builds this version and checks it matches your `phase_oracle`.""")

ex(
r'''def phase_kickback_oracle(n, marked):
    "U_f onto an ancilla (qubit n) held in |->. Data register = qubits 0..n-1."
    qc = QuantumCircuit(n + 1, name="U_f")
    qc.x(n); qc.h(n)                                  # ancilla -> |->
    for w in marked:
        zero_qubits = [j for j in range(n) if ((w >> j) & 1) == 0]
        if zero_qubits:
            qc.x(zero_qubits)
        qc.mcx(list(range(n)), n)                     # flip ancilla iff data == w
        if zero_qubits:
            qc.x(zero_qubits)
    qc.h(n); qc.x(n)                                  # ancilla -> |0>  (disentangle)
    return qc

# Verify: data-register amplitudes match the ancilla-free phase_oracle.
n, marked = 4, [3, 6, 13]
a = QuantumCircuit(n);     a.h(range(n)); a.compose(phase_oracle(n, marked), inplace=True)
b = QuantumCircuit(n + 1); b.h(range(n)); b.compose(phase_kickback_oracle(n, marked), inplace=True)
same = np.allclose(amplitudes(a), amplitudes(b)[:2**n], atol=1e-9)
print("phase kickback reproduces Z_f:", same); assert same''',
r'''def phase_kickback_oracle(n, marked):
    "U_f onto an ancilla (qubit n) held in |->. Data register = qubits 0..n-1."
    qc = QuantumCircuit(n + 1, name="U_f")
    # --- TODO (Exercise 1b, optional) --------------------------------------
    # 1. put the ancilla (qubit n) into |->  :  qc.x(n); qc.h(n)
    # 2. for each w in marked: X-sandwich the data qubits and flip the ancilla
    #    with a multi-controlled-X:  qc.mcx(range(n), n)
    # 3. return the ancilla to |0> :  qc.h(n); qc.x(n)
    raise NotImplementedError("Implement the phase-kickback oracle")
    # --- END TODO ----------------------------------------------------------
    return qc

# Verify: data-register amplitudes match the ancilla-free phase_oracle.
n, marked = 4, [3, 6, 13]
a = QuantumCircuit(n);     a.h(range(n)); a.compose(phase_oracle(n, marked), inplace=True)
b = QuantumCircuit(n + 1); b.h(range(n)); b.compose(phase_kickback_oracle(n, marked), inplace=True)
same = np.allclose(amplitudes(a), amplitudes(b)[:2**n], atol=1e-9)
print("phase kickback reproduces Z_f:", same)
assert same, ("phase-kickback oracle does not match phase_oracle -- check the |-> prep "
              "(x,h on qubit n), the mcx(range(n), n) inside the X-sandwich, and the "
              "ancilla uncompute (h,x on qubit n).")''')

# ============================================================ 4. DIFFUSER
md(r"""## 4 · Exercise 2 — the diffuser $D$ (inversion about the mean)

The oracle alone only *marks* solutions — measurement probabilities (amplitudes squared)
don't change. The **diffuser** does the amplification. It reflects the state about the
uniform superposition $|u\rangle$:
$$
D = 2|u\rangle\langle u| - I
  = H^{\otimes n}\,\big(2|0\rangle\langle0| - I\big)\,H^{\otimes n}.
$$
The inner operator flips every basis state's sign **except** $|0\dots0\rangle$; up to a
global phase that is the same as "flip only $|0\dots0\rangle$", which is again an
X-sandwiched MCZ (all-zeros instead of a specific $w$).

Concretely: $H^{\otimes n}$, then $X^{\otimes n}$, then MCZ, then $X^{\otimes n}$, then $H^{\otimes n}$.

Its effect on the amplitudes is beautifully simple — **inversion about the mean** $\mu$:
$$
a_i \;\longmapsto\; 2\mu - a_i .
$$
Amplitudes below the mean (the negative solutions) get reflected *above* it and grow.""")

ex(
r'''def diffuser(n):
    "D = 2|u><u| - I : reflect the state about the uniform superposition |u>."
    qc = QuantumCircuit(n, name="Diffuser")
    qc.h(range(n))
    qc.x(range(n))
    qc.h(n - 1)
    qc.mcx(list(range(n - 1)), n - 1)
    qc.h(n - 1)
    qc.x(range(n))
    qc.h(range(n))
    return qc

diffuser(4).draw("mpl");''',
r'''def diffuser(n):
    "D = 2|u><u| - I : reflect the state about the uniform superposition |u>."
    qc = QuantumCircuit(n, name="Diffuser")
    # --- TODO (Exercise 2) -------------------------------------------------
    # D = H^n . (reflection that flips ONLY |0...0>) . H^n
    # Build it in three conceptual steps:
    #   (a) an H layer on all n qubits;
    #   (b) the "flip only |0...0>" reflection -- this is the SAME X-sandwich + MCZ
    #       trick you wrote in the oracle, but now the target state is |0...0>.
    #       (Which qubits get the X-sandwich when every target bit is 0?)
    #   (c) another H layer on all n qubits.
    raise NotImplementedError("Implement the diffuser")
    # --- END TODO ----------------------------------------------------------
    return qc

diffuser(4).draw("mpl");''')

code(r"""# See 'inversion about the mean': amplitudes after oracle vs after oracle+diffuser.
n, marked = 4, [3, 6, 13]
after_oracle = QuantumCircuit(n); after_oracle.h(range(n))
after_oracle.compose(phase_oracle(n, marked), inplace=True)
a1 = np.real(amplitudes(after_oracle)) * np.sqrt(2**n)

after_diff = after_oracle.copy(); after_diff.compose(diffuser(n), inplace=True)
# NOTE: the H-X-MCZ-X-H sequence realises D = 2|u><u|-I up to an overall factor of -1
# (a global phase -- it never changes any probability). We flip that sign back here so the
# plot literally shows the reflection D:  each amplitude a -> 2*mean - a.
a2 = -np.real(amplitudes(after_diff)) * np.sqrt(2**n)

mean1 = a1.mean()
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2), sharey=True)
for axi, a, ttl in [(ax[0], a1, "after oracle"), (ax[1], a2, "after oracle + diffuser")]:
    axi.bar(range(2**n), a, color=["crimson" if i in marked else "steelblue" for i in range(2**n)])
    axi.axhline(mean1, color="green", ls="--", lw=1, label=f"mean of left plot = {mean1:.2f}")
    axi.axhline(0, color="k", lw=0.6); axi.set_xticks(range(2**n)); axi.set_title(ttl); axi.legend(loc="upper right")
ax[0].set_ylabel(r"amplitude $\times\sqrt{N}$"); plt.tight_layout(); plt.show()
print("Each amplitude a -> 2*mean - a (reflection about the green line): the marked (red)")
print("amplitudes were below the mean, so they flip above it and GROW.")
assert min(a2[i] for i in marked) > max(a2[i] for i in range(2**n) if i not in marked), \
    'After the diffuser the marked amplitudes should be the largest -- check your diffuser.'
""")

# ============================================================ 5. ASSEMBLE
md(r"""## 5 · Exercise 3 — assemble the Grover circuit

One **Grover iteration** is $G = D\,Z_f$: reflect about $|A_0\rangle$ (oracle), then
reflect about $|u\rangle$ (diffuser). Two reflections = a **rotation by $2\theta$** toward
the solutions. The full algorithm is:

1. prepare $|u\rangle = H^{\otimes n}|0\rangle$;
2. apply $G$ exactly $k$ times;
3. measure.""")

ex(
r'''def grover_circuit(n, marked, iterations):
    qc = QuantumCircuit(n)
    qc.h(range(n))                               # step 1: |u>
    oracle, diff = phase_oracle(n, marked), diffuser(n)
    for _ in range(iterations):                  # step 2: repeat G = D . Z_f
        qc.compose(oracle, inplace=True)
        qc.compose(diff,   inplace=True)
    qc.measure_all()                             # step 3: measure
    return qc

grover_circuit(4, [3, 6, 13], 1).draw("mpl", fold=-1);''',
r'''def grover_circuit(n, marked, iterations):
    qc = QuantumCircuit(n)
    # --- TODO (Exercise 3) -------------------------------------------------
    # 1. prepare |u> with a layer of H
    # 2. loop `iterations` times, composing phase_oracle(n, marked) then diffuser(n)
    #    onto qc  (qc.compose(sub, inplace=True))
    # 3. qc.measure_all()
    raise NotImplementedError("Assemble the Grover circuit")
    # --- END TODO ----------------------------------------------------------
    return qc

grover_circuit(4, [3, 6, 13], 1).draw("mpl", fold=-1);''')

# ============================================================ 6. ITERATIONS
md(r"""## 6 · Exercise 4 — how many iterations?

After $k$ iterations the state is $\cos((2k{+}1)\theta)\,|A_0\rangle + \sin((2k{+}1)\theta)\,|A_1\rangle$
with $\theta = \arcsin\sqrt{M/N}$. We want $(2k{+}1)\theta \approx \tfrac{\pi}{2}$, so:
$$
k \;\approx\; \frac{\pi}{4\theta} - \frac12,
\qquad
P_{\text{success}} = \sin^2\!\big((2k{+}1)\theta\big).
$$
Round $k$ to the nearest integer. **More is not better:** overshoot and you rotate *past*
the solution axis and the probability drops again (we'll see this next).""")

ex(
r'''def optimal_iterations(N, M):
    "Return (theta, k, P_success) for N candidates and M solutions."
    theta = np.arcsin(np.sqrt(M / N))
    k = round(np.pi / (4 * theta) - 0.5)
    p_success = np.sin((2 * k + 1) * theta) ** 2
    return theta, k, p_success

N, M = 2**4, 3
theta, k, p = optimal_iterations(N, M)
print(f"theta      = {np.degrees(theta):.2f} deg")
print(f"optimal k  = {k}")
print(f"P_success  = {p:.4f}  (theory)")''',
r'''def optimal_iterations(N, M):
    "Return (theta, k, P_success) for N candidates and M solutions."
    # --- TODO (Exercise 4) -------------------------------------------------
    # theta     = arcsin( sqrt(M/N) )                 -> np.arcsin, np.sqrt
    # k         = round( pi/(4*theta) - 1/2 )
    # p_success = sin( (2k+1)*theta )**2
    raise NotImplementedError("Compute theta, k, and P_success")
    # --- END TODO ----------------------------------------------------------
    return theta, k, p_success

N, M = 2**4, 3
theta, k, p = optimal_iterations(N, M)
print(f"theta      = {np.degrees(theta):.2f} deg")
print(f"optimal k  = {k}")
print(f"P_success  = {p:.4f}  (theory)")''')

# ============================================================ 7. RUN
md(r"""## 7 · Run it — does theory match the simulator?

Everything comes together: build the circuit with the optimal $k$, run it, and compare
the measured probability of landing on a solution with the theoretical $P_{\text{success}}$.""")

code(r"""n, marked = 4, [3, 6, 13]
N, M = 2**n, len(marked)
theta, k, p_theory = optimal_iterations(N, M)

shots = 20000
counts = run_counts(grover_circuit(n, marked, k), shots=shots)
p_meas = sum(v for key, v in counts.items() if int(key, 2) in marked) / shots

print(f"iterations k         : {k}")
print(f"P(solution) measured : {p_meas:.4f}")
print(f"P(solution) theory   : {p_theory:.4f}")

# Custom bar chart so we control the per-bar colour (Qiskit's plot_histogram ignores a
# per-bar colour list). Solutions in red should tower over everything else.
probs = np.zeros(2**n)
for key, v in counts.items():
    probs[int(key, 2)] = v / shots
plt.figure(figsize=(12, 3.5))
plt.bar(range(2**n), probs, color=["crimson" if i in marked else "steelblue" for i in range(2**n)])
plt.xlabel("measured state (integer)"); plt.ylabel("probability")
plt.title(f"Grover with k={k}: solutions {marked} (red) dominate")
plt.xticks(range(2**n)); plt.show()""")

# ============================================================ 8. VISUALISE
md(r"""## 8 · Visualise amplitude amplification

Two views of the same story. **Left:** success probability vs. number of iterations —
the simulator (dots) tracks the theoretical $\sin^2((2k{+}1)\theta)$ curve, peaks at the
optimal $k$, then *falls* if you over-rotate. **Right:** the state as a vector in the
$(|A_0\rangle, |A_1\rangle)$ plane, rotating $2\theta$ per iteration toward the solution axis.""")

code(r"""n, marked = 4, [3, 6, 13]
N, M = 2**n, len(marked)
theta, k_opt, _ = optimal_iterations(N, M)

k_max = 8
ks = list(range(k_max + 1))
p_theory_curve = [np.sin((2*kk + 1) * theta)**2 for kk in ks]
shots = 8000
p_meas_curve = []
for kk in ks:
    c = run_counts(grover_circuit(n, marked, kk), shots=shots)
    p_meas_curve.append(sum(v for key, v in c.items() if int(key, 2) in marked) / shots)

fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 4.2))

# Left: probability vs iterations
kk_fine = np.linspace(0, k_max, 300)
axL.plot(kk_fine, np.sin((2*kk_fine + 1) * theta)**2, color="steelblue", label="theory")
axL.scatter(ks, p_meas_curve, color="crimson", zorder=3, label="simulator")
axL.axvline(k_opt, color="green", ls="--", label=f"optimal k = {k_opt}")
axL.set_xlabel("Grover iterations k"); axL.set_ylabel("P(solution)")
axL.set_title("Too many iterations = over-rotation!"); axL.set_ylim(0, 1.05); axL.legend()

# Right: rotation in the 2-D subspace (solid = up to the optimum, dashed = over-rotation)
axR.set_aspect("equal"); axR.set_title(r"State in the $(|A_0\rangle,|A_1\rangle)$ plane")
k_show = min(k_opt + 2, k_max)                       # draw a couple of steps past the optimum
ang_max = max((2*k_show + 1) * theta, np.pi/2)
th = np.linspace(0, ang_max, 200)
axR.plot(np.cos(th), np.sin(th), color="lightgray", lw=1)
axR.arrow(0, 0, 1, 0, head_width=0.03, color="gray"); axR.text(1.02, 0.02, r"$|A_0\rangle$")
axR.arrow(0, 0, 0, 1, head_width=0.03, color="gray"); axR.text(0.03, 1.05, r"$|A_1\rangle$")
for kk in range(k_show + 1):
    ang = (2*kk + 1) * theta
    if kk == k_opt:   c, ls, alpha = "crimson",   "-",  0.95     # the optimum
    elif kk < k_opt:  c, ls, alpha = "steelblue", "-",  0.9      # approaching
    else:             c, ls, alpha = "gray",      "--", 0.6      # over-rotation: past |A1>
    axR.arrow(0, 0, np.cos(ang), np.sin(ang), head_width=0.025, color=c, alpha=alpha,
              linestyle=ls, length_includes_head=True)
    axR.text(1.06*np.cos(ang), 1.06*np.sin(ang), f"k={kk}", color=c, fontsize=9,
             ha="center", va="center")
axR.set_xlim(-1.25, 1.25); axR.set_ylim(-0.25, 1.20)
plt.tight_layout(); plt.show()
print(f"Each iteration rotates the state by 2*theta = {np.degrees(2*theta):.1f} degrees toward |A1>.")
print("Solid arrows climb to the optimum; dashed arrows overshoot past |A1> (probability falls).")""")

# ============================================================ 9. CHALLENGE
md(r"""## 9 · Challenge — build your own oracle 🔎

The oracle is the *only* place the problem enters. Everything else is problem-independent.
So Grover can search **any** predicate you can write as a circuit — here we cheat and derive
the marked set from a plain Python predicate, then let Grover find the answers.

**Task:** pick a predicate on 5-bit integers (e.g. *"multiples of 5"*, *"has exactly three
1-bits"*, *"a perfect square"*), compute its `marked` list, choose the optimal `k`, run
Grover, and confirm the solutions dominate the histogram. Try changing the predicate and
watch how $k$ and the peak probability change with the number of solutions $M$.""")

ex(
r'''# Example predicate: 5-bit numbers divisible by 7 (M=4 -> this one needs k = 2 iterations).
n = 5
predicate = lambda x: x % 7 == 0 and x != 0
marked = [x for x in range(2**n) if predicate(x)]
N, M = 2**n, len(marked)
print("marked =", marked, " (M =", M, ")")

theta, k, p_theory = optimal_iterations(N, M)
shots = 20000
counts = run_counts(grover_circuit(n, marked, k), shots=shots)
p_meas = sum(v for key, v in counts.items() if int(key, 2) in marked) / shots
print(f"k = {k},  P_theory = {p_theory:.3f},  P_measured = {p_meas:.3f}")

probs = np.zeros(2**n)
for key, v in counts.items():
    probs[int(key, 2)] = v / shots
plt.figure(figsize=(13, 3.5))
plt.bar(range(2**n), probs, color=["crimson" if i in marked else "steelblue" for i in range(2**n)])
plt.xlabel("measured state (integer)"); plt.ylabel("probability")
plt.title(f"multiples of 7 (n={n}): solutions {marked} (red)")
plt.xticks(range(2**n)); plt.show()''',
r'''# --- Your turn -------------------------------------------------------------
n = 5
predicate = lambda x: x % 7 == 0 and x != 0     # <-- change me!
marked = [x for x in range(2**n) if predicate(x)]
N, M = 2**n, len(marked)
print("marked =", marked, " (M =", M, ")")

# TODO: use optimal_iterations(N, M) to get k, run grover_circuit(n, marked, k),
#       compute the measured success probability, and plot the histogram (see §7).
raise NotImplementedError("Run Grover on your own predicate")''')

# ============================================================ 10. RECAP
md(r"""## 10 · Recap

* **Oracle $Z_f$** flips the phase of solutions (a reflection about $|A_0\rangle$) —
  the *only* problem-specific part, and where **phase kickback** turns a Boolean $U_f$ into $Z_f$.
* **Diffuser $D$** reflects about $|u\rangle$ — "inversion about the mean" — amplifying
  whatever the oracle marked.
* **$G = D\,Z_f$** rotates the state by $2\theta$ per step in the 2-D solution plane;
  repeat $k \approx \frac{\pi}{4}\sqrt{N/M}$ times and **stop** — over-rotation *lowers* the probability.
* Result: a **quadratic** speed-up, $O(\sqrt N)$ vs $O(N)$.

**Go further:** Qiskit ships `qiskit.circuit.library.grover_operator` and the
`GroverOperator`/amplitude-estimation tooling; the Qiskit textbook chapter on Grover has
more worked examples. Try scaling to $n=7,8$ and watch $k$ grow like $\sqrt N$.

*Great work — you built Grover's algorithm from scratch!* 🎉""")

# ---------------------------------------------------------------- emit notebooks
_counter = [0]
def cell(cell_type, text, tags=None):
    _counter[0] += 1
    c = {"cell_type": cell_type, "id": f"cell-{_counter[0]:02d}",
         "metadata": {}, "source": text.splitlines(keepends=True)}
    if tags:
        c["metadata"]["tags"] = tags
    if cell_type == "code":
        c["outputs"] = []
        c["execution_count"] = None
    return c

def build(which):
    _counter[0] = 0
    cells = []
    for spec in CELLS:
        if spec[0] == "md":
            cells.append(cell("markdown", spec[1]))
        elif spec[0] == "code":
            cells.append(cell("code", spec[1]))
        elif spec[0] == "ex":
            _, sol, stu = spec
            if which == "solution":
                cells.append(cell("code", sol, tags=["solution"]))
            else:
                cells.append(cell("code", stu, tags=["exercise"]))
    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }
    return nb

for which, fname in [("student", "Grover_Lab_Student.ipynb"),
                     ("solution", "Grover_Lab_Solution.ipynb")]:
    with open(os.path.join(OUT_DIR, fname), "w") as fh:
        json.dump(build(which), fh, indent=1)
    print("wrote", fname, "-", len(build(which)["cells"]), "cells")
