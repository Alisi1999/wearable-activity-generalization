"""Regenerate training-only results and byte-compare committed artifacts."""
import argparse
import hashlib
import json

from compare_models import evaluate
from pathlib import Path
import subprocess
import sys
import tempfile

ARTIFACTS = (
    "oof_predictions.csv",
    "fold_scores.csv",
    "validation_summary.json",
    "gyro_condition_oof_predictions.csv",
    "gyro_condition_fold_scores.csv",
    "gyro_condition_summary.json",
    "participant_scores.csv",
    "participant_scores.svg",
    "model_comparison.json",
)


def _run(command, project_directory):
    print("$", " ".join(str(part) for part in command))
    completed = subprocess.run(
        [str(part) for part in command],
        cwd=project_directory,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    if completed.stdout:
        print(completed.stdout.rstrip())


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reproduce(dataset_directory, reference_directory):
    project_directory = Path(__file__).resolve().parent
    dataset_directory = dataset_directory.resolve()
    reference_directory = reference_directory.resolve()
    if not (dataset_directory / "train").is_dir():
        raise FileNotFoundError(f"missing training split: {dataset_directory / 'train'}")

    with tempfile.TemporaryDirectory(prefix="wearable-reproduction-") as temporary:
        generated_directory = Path(temporary) / "results"
        commands = (
            (
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-v",
            ),
            (
                sys.executable,
                "run_validation.py",
                dataset_directory,
                generated_directory,
            ),
            (
                sys.executable,
                "run_gyro_experiment.py",
                dataset_directory,
                generated_directory,
            ),
            (sys.executable, "compute_participant_scores.py", generated_directory),
            (sys.executable, "plot_participant_scores.py", generated_directory),
        )
        for command in commands:
            _run(command, project_directory)

        comparison = evaluate(dataset_directory)
        (generated_directory / "model_comparison.json").write_text(
            json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
        )
        verify_artifacts(generated_directory, reference_directory)


def verify_artifacts(generated_directory, reference_directory):
    print("Verified byte-identical artifacts:")
    for name in ARTIFACTS:
        expected = reference_directory / name
        generated = generated_directory / name
        if not expected.is_file():
            raise FileNotFoundError(f"missing committed artifact: {expected}")
        if not generated.is_file():
            raise FileNotFoundError(f"missing generated artifact: {generated}")
        expected_digest = _sha256(expected)
        generated_digest = _sha256(generated)
        if generated_digest != expected_digest:
            raise RuntimeError(
                f"artifact mismatch for {name}: "
                f"expected {expected_digest}, generated {generated_digest}"
            )
        print(f"  {expected_digest}  {name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_directory", type=Path)
    parser.add_argument(
        "--reference-directory", type=Path, default=Path("results")
    )
    arguments = parser.parse_args()
    reproduce(arguments.dataset_directory, arguments.reference_directory)
