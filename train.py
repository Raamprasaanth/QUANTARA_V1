"""
QUANTARA v5 - single entry point.

    python train.py audit         corrected clinical metrics (malignant = positive)   ~1 s
    python train.py pathq         PathQ: learning curve + explain + noise + sim + report   ~40-60 min CPU
    python train.py pathq-quick   tiny smoke-test of every PathQ experiment            ~2 min
    python train.py sim           only the SYNTHETIC early-detection stress test
    python train.py report        rebuild figures / tables from existing raw results
    python train.py app           launch the Streamlit app
    python train.py hardware      how to run on IBM Quantum hardware (template, untested)

The original Phase-1 pipeline (src/preprocessing.py -> classical_models.py ->
quantum_model.py -> hybrid_quantum_v3.py -> quantara_v4_trainable.py) is unchanged
and can still be run module by module; saved models are in models/.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main(argv):
    cmd = argv[1] if len(argv) > 1 else "help"
    if cmd == "audit":
        from src.clinical_metrics_fix import main as audit

        print(audit()[["model", "FN_malignant_missed", "sensitivity_malignant"]].round(4).to_string(index=False))
    elif cmd == "pathq":
        from src.pathq import benchmark as B, early_detection as E, report as R

        B.run_learning_curve(repeats=8, epochs=80)
        B.run_explain()
        B.run_noise()
        E.run()
        R.make_all()
    elif cmd == "pathq-quick":
        from src.pathq import benchmark as B, early_detection as E, report as R

        B.run_learning_curve(sizes=(6, 16), repeats=1, epochs=10, verbose=False)
        B.run_explain(epochs=20)
        B.run_noise(n_train=12, repeats=1, epochs=10, noise_levels=(0.0, 0.01), shot_levels=(200,))
        E.run(seeds=(0,), epochs=10)
        R.make_all()
    elif cmd == "sim":
        from src.pathq import early_detection as E, report as R

        E.run()
        R.sim_report()
    elif cmd == "report":
        from src.pathq import report as R

        R.make_all()
    elif cmd == "app":
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "app.py")])
    elif cmd == "hardware":
        print((ROOT / "docs" / "HARDWARE.md").read_text())
    else:
        print(__doc__)


if __name__ == "__main__":
    main(sys.argv)
