"""Master runner that executes all labs in src/ and validates generated outputs."""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
OUTPUTS_DIR = ROOT / "outputs"

EXPECTED_OUTPUTS = {
    "lab01_math_gradient_descent.py": "lab01_gradient_descent.png",
    "lab02_eda_and_data_cleaning.py": "lab02_eda_cleaning.png",
    "lab03_ab_testing_and_statistics.py": "lab03_ab_testing_peeking.png",
    "lab04_bias_variance_and_leakage.py": "lab04_bias_variance_leakage.png",
    "lab05_classification_ensembles_calibration.py": "lab05_ensembles_calibration.png",
    "lab06_unsupervised_and_mlp_from_scratch.py": "lab06_unsupervised_and_mlp.png",
    "lab07_cellpose_single_cell_modeling.py": "lab07_cellpose_cell_modeling.png",
    "lab08_databases_data_types_and_pit_joins.py": "lab08_databases_pit_joins.png",
}


def main() -> int:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    lab_files = sorted(SRC_DIR.glob("lab*.py"))
    if not lab_files:
        print("ERROR: No lab*.py files found in src/", file=sys.stderr)
        return 1

    print(f"Running {len(lab_files)} labs from {SRC_DIR}...\n")
    failures: list[str] = []
    rows: list[tuple[str, str, float, str]] = []

    for script in lab_files:
        t0 = time.perf_counter()
        proc = subprocess.run(
            [sys.executable, str(script)],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
        )
        elapsed = time.perf_counter() - t0
        expected_png = EXPECTED_OUTPUTS.get(script.name)
        png_path = OUTPUTS_DIR / expected_png if expected_png else None

        if proc.returncode != 0:
            failures.append(script.name)
            rows.append((script.name, "FAIL", elapsed, f"exit={proc.returncode}"))
            print(f"--- FAILURE: {script.name} ---")
            if proc.stdout.strip():
                print(proc.stdout.strip())
            if proc.stderr.strip():
                print(proc.stderr.strip())
            continue

        if png_path is not None and (not png_path.exists() or png_path.stat().st_size == 0):
            failures.append(script.name)
            rows.append((script.name, "FAIL", elapsed, f"missing/empty {expected_png}"))
            continue

        size_kb = f"{png_path.stat().st_size / 1024:.1f} KB" if png_path else "n/a"
        rows.append((script.name, "PASS", elapsed, f"{expected_png} ({size_kb})"))
        print(proc.stdout.strip())

    print("\n" + "=" * 86)
    print(f"{'Lab Script':<48} {'Status':<8} {'Time':>7}  {'Output'}")
    print("-" * 86)
    for name, status, elapsed, note in rows:
        print(f"{name:<48} {status:<8} {elapsed:>6.2f}s  {note}")
    print("=" * 86)

    if failures:
        print(f"\nFAILED ({len(failures)}/{len(lab_files)}): {', '.join(failures)}", file=sys.stderr)
        return 1

    print(f"\nALL {len(lab_files)} LABS PASSED AND OUTPUT FIGURES VERIFIED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
