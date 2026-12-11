"""
TEMPLATE - run the trained PathQ circuit on a real IBM quantum backend.

STATUS: UNTESTED.  This file was written without access to IBM Quantum
credentials or network access to IBM services, so it has never been executed
against real hardware.  Treat it as a starting point and expect to adapt it to
the current pennylane-qiskit / qiskit-ibm-runtime API.  See docs/HARDWARE.md.

    pip install pennylane-qiskit qiskit-ibm-runtime
    export QISKIT_IBM_TOKEN=...          # free IBM Quantum account
    python -m src.pathq.hardware_template
"""
from __future__ import annotations

import os

import numpy as np

from . import data as D
from . import pathways as P
from .benchmark import OUT
from .circuit import PathQClassifier


def main(n_patients: int = 8, shots: int = 2000):
    try:
        import pennylane as qml
        from qiskit_ibm_runtime import QiskitRuntimeService
    except ImportError as err:  # pragma: no cover
        raise SystemExit(f"Missing optional dependency: {err}. See docs/HARDWARE.md")

    token = os.environ.get("QISKIT_IBM_TOKEN")
    if not token:
        raise SystemExit("Set QISKIT_IBM_TOKEN first.")

    X, y, ids = D.load_golub()
    scorer = P.PathwayScorer().fit(X)
    S = scorer.transform(X)
    amap = P.AngleMapper().fit(S)
    A = amap.transform(S)
    params = np.load(OUT / "pathq_bio_model_params.npy")
    model = PathQClassifier.from_params(P.curated_edges(), params, A)

    service = QiskitRuntimeService(channel="ibm_quantum_platform", token=token)
    backend = service.least_busy(operational=True, simulator=False, min_num_qubits=P.N_QUBITS)
    print("Backend:", backend.name)

    # swap the simulator device for the hardware device (plugin-specific API)
    dev = qml.device("qiskit.remote", wires=P.N_QUBITS, backend=backend, shots=shots)
    model._qnodes[("hw", shots, 0.0)] = qml.QNode(
        model._get_qnode().func, dev, interface="autograd", diff_method=None
    )
    idx = np.arange(n_patients)
    p_hw = 1 / (1 + np.exp(-(np.stack(model._qnodes[("hw", shots, 0.0)](
        A[idx], *model._unpack(np.asarray(model.params_))[:2]), axis=1)
        @ np.asarray(model._unpack(np.asarray(model.params_))[2])
        + float(model._unpack(np.asarray(model.params_))[3]))))
    p_sim = model.predict_proba(A[idx])
    for i, a, b in zip(idx, p_sim, p_hw):
        print(f"{ids[i]:8s} simulator P(AML)={a:.3f}  hardware P(AML)={b:.3f}")


if __name__ == "__main__":
    main()
