# dev/ — how the lab notebooks are generated

Both `Grover_Lab_Student.ipynb` and `Grover_Lab_Solution.ipynb` are generated from a **single
shared cell list** so the two versions can never drift apart. To change a cell, edit
`build_notebooks.py` (not the .ipynb files directly), then regenerate:

```bash
source ../.venv/bin/activate      # or your own env with qiskit, qiskit-aer, matplotlib, pylatexenc
OUT_DIR=".." python build_notebooks.py
```

`grover_ref.py` is the standalone verification harness: it checks the oracle sign-flips,
phase-kickback ≡ phase-oracle, full Grover vs. theory, and the over-rotation behaviour.

```bash
python grover_ref.py              # prints checks; ends with "ALL CHECKS PASSED"
```

Optional end-to-end check that every solution cell runs:
```bash
jupyter nbconvert --to notebook --execute ../Grover_Lab_Solution.ipynb --stdout > /dev/null
```
