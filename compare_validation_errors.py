"""Compare validation errors by encoder, decision threshold, and training seed."""

import csv
from collections import Counter
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "artifacts/final/classification"


def load_predictions(model, seed):
    path = RESULTS / model / seed / "validation_predictions.csv"
    predictions = {}
    with path.open(newline="", encoding="utf-8") as source:
        for row in csv.DictReader(source):
            key = row["row_id"]
            truth = row["true_label"]
            predicted = row["predicted_at_selected_threshold"]
            default = row["predicted_at_0.5"]
            if key in predictions or {truth, predicted, default} - {"0", "1"}:
                raise ValueError(f"Duplicate ID or invalid label in {path}: {key}")
            predictions[key] = (truth, predicted, default)
    return predictions


def report_diagnostics(runs):
    print("\nThreshold effect on the same validation messages")
    print("Model Seed      Threshold   Spam caught/total   Ham flagged/total   Spam F1")
    for (model, seed), rows in runs.items():
        for index, threshold in ((2, "0.5"), (1, "selected")):
            counts = Counter((row[0], row[index]) for row in rows.values())
            tp, fp = counts["1", "1"], counts["0", "1"]
            fn, tn = counts["1", "0"], counts["0", "0"]
            denom = 2 * tp + fp + fn
            f1 = 2 * tp / denom if denom else 0.0
            print(f"{model:5} {seed}  {threshold:8}    {tp:3}/{tp+fn:<5}           "
                  f"{fp:3}/{fp+tn:<5}        {f1:.3f}")

    print("\nErrors repeated across all three seeds at selected thresholds")
    reference = next(iter(runs.values()))
    for rows in runs.values():
        if rows.keys() != reference.keys() or any(
            row[0] != reference[key][0] for key, row in rows.items()
        ):
            raise ValueError("Cannot compare different validation examples across runs")
    for truth, label in (("1", "Spam missed"), ("0", "Ham flagged")):
        persistent = {}
        for model in ("cnn", "mean"):
            errors = [
                {key for key, (actual, selected, _) in rows.items()
                 if actual == truth and selected != actual}
                for (name, seed), rows in runs.items() if name == model
            ]
            persistent[model] = set.intersection(*errors)
        shared = persistent["cnn"] & persistent["mean"]
        total = sum(row[0] == truth for row in reference.values())
        print(f"{label} (out of {total}): CNN {len(persistent['cnn'])}, "
              f"mean {len(persistent['mean'])}, both {len(shared)}")


def main():
    runs = {}
    print("Seed     Class   Both right  CNN only right  Mean only right  Both wrong")
    for seed in ("seed_539", "seed_540", "seed_541"):
        cnn = load_predictions("cnn", seed)
        mean = load_predictions("mean", seed)
        runs["cnn", seed] = cnn
        runs["mean", seed] = mean
        if cnn.keys() != mean.keys():
            raise ValueError(f"Validation row IDs differ for {seed}")
        counts = Counter()
        for key, (truth, prediction, _) in cnn.items():
            mean_truth, mean_prediction, _ = mean[key]
            if truth != mean_truth:
                raise ValueError(f"Conflicting labels for {key}")
            counts[truth, prediction == truth, mean_prediction == truth] += 1
        for truth, label in (("0", "ham"), ("1", "spam")):
            both = counts[truth, True, True]
            cnn_only = counts[truth, True, False]
            mean_only = counts[truth, False, True]
            neither = counts[truth, False, False]
            print(f"{seed} {label:5} {both:11} {cnn_only:15} {mean_only:16} {neither:11}")

    report_diagnostics(runs)


if __name__ == "__main__":
    main()
