"""Freeze the integrated system, then explicitly evaluate the lexical baseline.

Neither freeze nor development inspection opens the held-out test CSV.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .train_final import (ROOT, choose_threshold, compute_metrics, load_partition,
                          sha256, utc_now, verify_frozen_selection, write_json,
                          write_predictions)
from .retrieval import SimilarMessageRetriever

FINAL = ROOT / "artifacts/final"
SYSTEM = FINAL / "frozen_system.json"


def freeze():
    if SYSTEM.exists():
        raise RuntimeError("System is already frozen; no implicit replacement.")
    if (FINAL / "classification/test_evaluation").exists() or (FINAL / "retrieval_test").exists():
        raise RuntimeError("Held-out evaluation already exists; this cannot be a pre-test freeze.")
    selection_path = FINAL / "classification/frozen_selection.json"
    selection = verify_frozen_selection(selection_path)
    index_manifest = ROOT / "artifacts/retrieval/manifest.json"
    SimilarMessageRetriever.load(index_manifest.parent)
    dev_retrieval = ROOT / "artifacts/retrieval_eval/metrics.json"
    dev_results = json.loads(dev_retrieval.read_text(encoding="utf-8"))
    if dev_results["index_provenance"]["index_manifest_sha256"] != sha256(index_manifest):
        raise RuntimeError("Development retrieval diagnostics must match the frozen index.")
    baseline_path = ROOT / "models/tfidf_logistic.joblib"
    baseline = joblib.load(baseline_path)
    rows, dev_path = load_partition("validation")
    labels = np.array([int(row["label"] == "spam") for row in rows])
    probabilities = baseline["pipeline"].predict_proba([row["text"] for row in rows])[:, 1]
    selected, grid = choose_threshold(labels, probabilities)
    reference = {
        "description": "Existing November pilot TF-IDF logistic weights; final comparison uses the SAME dev threshold grid as neural models.",
        "model": "models/tfidf_logistic.joblib", "model_sha256": sha256(baseline_path),
        "validation_sha256": sha256(dev_path),
        "fixed_threshold": 0.5, "selected_threshold": selected["threshold"],
        "validation_fixed_threshold": compute_metrics(labels, probabilities, 0.5),
        "validation_selected_threshold": selected, "validation_grid": grid,
        "trained_again": False, "included_in_neural_demo_selection": False,
    }
    reference_path = FINAL / "logistic_reference/frozen_reference.json"
    write_json(reference_path, reference)
    chosen = selection["selected_for_demo"]
    candidate = next(c for c in selection["candidates"] if c["checkpoint"] == chosen["checkpoint"])
    demo_config = {
        "model": chosen["model_type"], "seed": chosen["seed"],
        "checkpoint": chosen["checkpoint"], "checkpoint_sha256": candidate["checkpoint_sha256"],
        "threshold": chosen["threshold"], "retrieval_index": "artifacts/retrieval",
        "selection_rule": selection["selection_rule"],
    }
    write_json(FINAL / "demo_config.json", demo_config)
    document = {
        "format": "g22_frozen_integrated_system_v1", "frozen": True,
        "frozen_at_utc": utc_now(),
        "classifier_selection_sha256": sha256(selection_path),
        "retrieval_manifest_sha256": sha256(index_manifest),
        "logistic_reference_sha256": sha256(reference_path),
        "demo_config_sha256": sha256(FINAL / "demo_config.json"),
        "freeze_code_sha256": sha256(Path(__file__)),
        "retrieval_dev_metrics_sha256": sha256(dev_retrieval),
        "retrieval_source_sha256": {name: sha256(ROOT / name) for name in ("src/retrieval.py", "src/evaluate_retrieval.py")},
        "test_policy": "Evaluate all frozen candidates and the reference once; do not retune or choose a model from test results.",
        "retrieval_policy": "Training-only index; <=20 positive lexical candidates; frozen MiniLM; top3. Label agreement is diagnostic only.",
    }
    write_json(SYSTEM, document)
    SYSTEM.with_suffix(".sha256").write_text(sha256(SYSTEM) + "\n", encoding="ascii")
    print(json.dumps({"frozen_system": str(SYSTEM), "demo": demo_config}, indent=2))


def verify_system() -> dict:
    if sha256(SYSTEM) != SYSTEM.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise RuntimeError("System freeze digest mismatch.")
    frozen = json.loads(SYSTEM.read_text(encoding="utf-8"))
    checks = {
        "artifacts/final/classification/frozen_selection.json": "classifier_selection_sha256",
        "artifacts/retrieval/manifest.json": "retrieval_manifest_sha256",
        "artifacts/final/logistic_reference/frozen_reference.json": "logistic_reference_sha256",
        "artifacts/final/demo_config.json": "demo_config_sha256",
        "src/finalize_system.py": "freeze_code_sha256",
    }
    if frozen.get("frozen") is not True:
        raise RuntimeError("System is not frozen.")
    for filename, key in checks.items():
        if sha256(ROOT / filename) != frozen[key]:
            raise RuntimeError(f"Frozen component changed: {filename}")
    for filename, digest in frozen["retrieval_source_sha256"].items():
        if sha256(ROOT / filename) != digest:
            raise RuntimeError(f"Frozen retrieval source changed: {filename}")
    return frozen


def evaluate_reference():
    verify_system()
    selection = verify_frozen_selection(FINAL / "classification/frozen_selection.json")
    reference = json.loads((FINAL / "logistic_reference/frozen_reference.json").read_text(encoding="utf-8"))
    path = ROOT / reference["model"]
    if sha256(path) != reference["model_sha256"]:
        raise RuntimeError("Frozen logistic baseline changed.")
    output = FINAL / "logistic_reference/test_evaluation"
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "started.json", {"started_at_utc": utc_now(), "system_sha256": sha256(SYSTEM)})
    rows, test_path = load_partition("test", frozen_selection=selection)
    model = joblib.load(path)
    labels = np.array([int(row["label"] == "spam") for row in rows])
    probabilities = model["pipeline"].predict_proba([row["text"] for row in rows])[:, 1]
    metrics = {
        "completed_at_utc": utc_now(), "count": len(rows), "test_csv_sha256": sha256(test_path),
        "test_fixed_threshold": compute_metrics(labels, probabilities, 0.5),
        "test_selected_threshold": compute_metrics(labels, probabilities, reference["selected_threshold"]),
        "selection_source": "validation, frozen before test", "system_sha256": sha256(SYSTEM),
    }
    write_predictions(output / "predictions.csv", rows, labels, probabilities, reference["selected_threshold"])
    write_json(output / "metrics.json", metrics)
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["freeze", "evaluate-reference", "verify"])
    command = parser.parse_args().command
    if command == "freeze":
        freeze()
    elif command == "evaluate-reference":
        evaluate_reference()
    else:
        print(json.dumps(verify_system(), indent=2))


if __name__ == "__main__":
    main()
