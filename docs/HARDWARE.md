# Running PathQ on real quantum hardware  (UNTESTED template)

**Honest status:** everything in this repository was validated on *simulators*
(ideal state-vector, depolarising density-matrix, finite-shot sampling).
No physical-hardware run has been performed, so no hardware result is claimed.

Why PathQ is a reasonable hardware candidate
* 8 qubits, 2 layers, **10 two-qubit ZZ couplings** (a dense circuit would need 28).
* Angle encoding + Z-basis read-out only, so no state-preparation subroutines.
* The trained model is tiny (68 quantum parameters + 18 head weights + 1 bias): inference only
  needs `n_patients x shots` circuit executions; training is done classically on a simulator.

Steps
1. Create a free IBM Quantum account and copy your API token.
2. `pip install pennylane-qiskit qiskit-ibm-runtime`
3. `export QISKIT_IBM_TOKEN=<token>` (Windows: `set QISKIT_IBM_TOKEN=<token>`)
4. `python -m src.pathq.hardware_template`

`src/pathq/hardware_template.py` loads the saved bio-graph model, builds a
`qiskit.remote` device on the least-busy backend and prints simulator-vs-hardware
probabilities for a handful of patients.  The plugin API changes between releases;
expect to adapt it.  The coupling graph must be transpiled to the chip's native
connectivity - the sparse bio-graph needs fewer SWAP gates than a dense one.
