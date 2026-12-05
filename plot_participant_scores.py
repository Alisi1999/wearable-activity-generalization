"""Plot paired participant macro-F1 scores from grouped OOF predictions."""
import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

INPUT_FILE = "participant_scores.csv"
OUTPUT_FILE = "participant_scores.svg"


def load_scores(path):
    with path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "participant",
        "fold",
        "windows",
        "full_sensors_macro_f1",
        "accelerometer_only_macro_f1",
        "macro_f1_delta",
    }
    if not rows or not required.issubset(rows[0]):
        raise RuntimeError("participant score CSV is empty or missing columns")

    participants = np.array([int(row["participant"]) for row in rows])
    full_scores = np.array([float(row["full_sensors_macro_f1"]) for row in rows])
    accelerometer_scores = np.array(
        [float(row["accelerometer_only_macro_f1"]) for row in rows]
    )
    saved_deltas = np.array([float(row["macro_f1_delta"]) for row in rows])
    measured_deltas = accelerometer_scores - full_scores
    if np.unique(participants).size != participants.size:
        raise RuntimeError("participant score CSV contains duplicate participants")
    if not np.isfinite(np.r_[full_scores, accelerometer_scores, saved_deltas]).all():
        raise RuntimeError("participant scores must be finite")
    if np.any(np.r_[full_scores, accelerometer_scores] < 0) or np.any(
        np.r_[full_scores, accelerometer_scores] > 1
    ):
        raise RuntimeError("macro-F1 scores must be between zero and one")
    if not np.allclose(saved_deltas, measured_deltas, atol=1e-12):
        raise RuntimeError("saved participant deltas do not match paired scores")
    return participants, full_scores, accelerometer_scores, measured_deltas


def plot_scores(input_path, output_path):
    participants, full_scores, accelerometer_scores, deltas = load_scores(input_path)
    order = np.argsort(full_scores)
    participants = participants[order]
    full_scores = full_scores[order]
    accelerometer_scores = accelerometer_scores[order]
    deltas = deltas[order]
    positions = np.arange(participants.size)

    matplotlib.rcParams["svg.fonttype"] = "none"
    matplotlib.rcParams["svg.hashsalt"] = "wearable-activity-generalization"
    figure, (score_axis, delta_axis) = plt.subplots(
        1,
        2,
        figsize=(12, 8),
        sharey=True,
        gridspec_kw={"width_ratios": (2.1, 1)},
    )
    for position, full_score, accelerometer_score in zip(
        positions, full_scores, accelerometer_scores
    ):
        score_axis.plot(
            [full_score, accelerometer_score],
            [position, position],
            color="#9ca3af",
            linewidth=1.5,
            zorder=1,
        )
    score_axis.scatter(
        full_scores,
        positions,
        color="#2563eb",
        marker="o",
        s=42,
        label="Full sensors",
        zorder=2,
    )
    score_axis.scatter(
        accelerometer_scores,
        positions,
        color="#0f766e",
        marker="^",
        s=48,
        label="Accelerometer only",
        zorder=3,
    )
    score_axis.set_yticks(positions, [f"P{participant:02d}" for participant in participants])
    score_axis.set_xlim(0.45, 1.02)
    score_axis.set_xlabel("Participant macro-F1")
    score_axis.set_ylabel("Training participant (sorted by full-sensor score)")
    score_axis.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    score_axis.legend(loc="lower right", frameon=False)

    colors = np.where(deltas >= 0, "#0f766e", "#c2410c")
    delta_axis.barh(positions, deltas, color=colors, height=0.62)
    delta_axis.axvline(0, color="#374151", linewidth=1)
    delta_limit = max(0.1, float(np.abs(deltas).max()) * 1.15)
    delta_axis.set_xlim(-delta_limit, delta_limit)
    delta_axis.set_xlabel("Macro-F1 delta\n(accelerometer only − full sensors)")
    delta_axis.grid(axis="x", color="#e5e7eb", linewidth=0.8)
    delta_axis.text(
        0.02,
        0.02,
        f"Mean paired delta: {deltas.mean():+.3f}\n"
        f"Improved: {(deltas > 0).sum()}  Worsened: {(deltas < 0).sum()}",
        transform=delta_axis.transAxes,
        fontsize=9,
        va="bottom",
    )

    figure.suptitle(
        "Participant-level grouped OOF macro-F1", fontsize=16, y=0.975
    )
    figure.text(
        0.5,
        0.94,
        "Official training split only · identical participant-grouped folds",
        ha="center",
        color="#4b5563",
        fontsize=10,
    )
    figure.tight_layout(rect=(0, 0, 1, 0.91))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, format="svg", metadata={"Date": None})
    plt.close(figure)

    rendered = output_path.read_text()
    if "Participant-level grouped OOF macro-F1" not in rendered:
        raise RuntimeError("rendered plot is missing its title")
    if not all(f"P{participant:02d}" in rendered for participant in participants):
        raise RuntimeError("rendered plot is missing participant labels")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results_directory", type=Path, nargs="?", default=Path("results"))
    arguments = parser.parse_args()
    plot_scores(
        arguments.results_directory / INPUT_FILE,
        arguments.results_directory / OUTPUT_FILE,
    )
    print(f"Verified {arguments.results_directory / OUTPUT_FILE}")
