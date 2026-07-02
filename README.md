# Grover's Algorithm — Qiskit Hands-On Lab

A ~60-minute, Qiskit-based workshop lab on **Grover's search algorithm**. Participants build
the algorithm from scratch — oracle, diffuser, iteration count — and watch amplitude
amplification happen. Ported and redesigned from a cudaq notebook to run on any Qiskit setup.

## Contents
| File | For | Description |
|------|-----|-------------|
| `Grover_Lab_Student.ipynb` | Participants | 6 fill-in-the-blank exercises (`### TODO`) |
| `Grover_Lab_Solution.ipynb` | TA | Same notebook with every blank filled + verified |
| `TA_GUIDE.md` | TA | Minute-by-minute plan, answers, pitfalls, FAQ |

## Quickstart
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install "qiskit>=1.2" qiskit-aer matplotlib pylatexenc
jupyter lab            # or: jupyter notebook / VS Code
```
Open a notebook and run **Kernel ▸ Restart & Run All**. Tested on **Qiskit 2.4** + **Aer 0.17**,
Python 3.12; works on Qiskit 1.2+.

## Run on Google Colab (no local install — best for workshops)
The notebooks are Colab-ready: the **first cell auto-installs Qiskit on Colab** and does nothing
on a local Jupyter, so the same file works everywhere. Two ways to open:

- **Upload:** [colab.research.google.com](https://colab.research.google.com) → *File ▸ Upload notebook* →
  pick `Grover_Lab_Student.ipynb`. Then *Runtime ▸ Run all*.
- **From GitHub/Drive:** push these files to a repo (or Drive), then open
  `https://colab.research.google.com/github/<user>/<repo>/blob/main/Grover_Lab_Student.ipynb`,
  or add an "Open in Colab" badge. For a class, share the student link; keep the solution to yourself.

Run the **first cell** (installs `qiskit qiskit-aer pylatexenc`, ~30–60 s on Colab), then the setup
cell, then work down. No GPU/runtime change needed — the Aer simulator runs on the free CPU tier.

## What it covers
1. The unstructured-search problem and the O(√N) vs O(N) speed-up.
2. **Oracle** `Z_f` — phase-flip solutions (MCZ + X-sandwich), and **phase kickback** from a
   Boolean `U_f`.
3. **Diffuser** `D = 2|u⟩⟨u| − I` — inversion about the mean.
4. **Grover iteration** `G = D·Z_f` and the **optimal iteration count** `k ≈ (π/4)√(N/M)`.
5. Running on the Aer simulator, reading the histogram, and **visualising amplitude
   amplification** as a rotation (including over-rotation when `k` is too large).
6. Challenge: build an oracle from any Python predicate.

Running example: `n = 4`, `marked = [3, 6, 13]` → optimal `k = 1`, P(success) ≈ 0.95.

## Note on the source
Adapted from `AndewNN/Quantum_Computing` (`Quantum_Ray_Tracing-Grover.ipynb`). Despite the
"Ray Tracing" title, that notebook is a general quantum-info → Grover tutorial built on **cudaq**;
this version is rewritten for **Qiskit** and re-scoped to a focused 1-hour Grover lab.
