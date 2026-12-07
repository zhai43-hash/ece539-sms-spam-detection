"""Final matched-encoder experiments, with a separate frozen held-out evaluation.

    python -m src.train_final train --seeds 539 540 541
    python -m src.train_final evaluate-test --selection artifacts/final/classification/frozen_selection.json

The train command ONLY opens training and validation CSVs. It freezes every
candidate checkpoint/threshold before the separate evaluate-test command can
open test.csv. Completed artifacts cannot be overwritten through this CLI.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import statistics
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn
import torch
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from .final_models import (MODEL_CONFIG, TOKEN_PATTERN, build_vocab, encode_texts,
                               encoding_statistics, load_final_checkpoint, make_paired_models,
                               tensor_state_hash)
except ImportError:  # Also supports `python src/train_final.py ...`.
    from final_models import (MODEL_CONFIG, TOKEN_PATTERN, build_vocab, encode_texts,
                              encoding_statistics, load_final_checkpoint, make_paired_models,
                              tensor_state_hash)


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/final/classification"
MODEL_OUT = ROOT / "models/final"
PROTOCOL = {
    "study": "matched_mean_pool_vs_conv_max_pool_encoder_comparison",
    "tokenizer": TOKEN_PATTERN,
    "normalization": "lowercase, collapse whitespace, then regex word tokens",
    "vocabulary_fit_partition": "train", "max_vocab_including_special_tokens": 5000,
    "min_token_frequency": 2, "max_length": 128,
    "model": MODEL_CONFIG,
    "cnn_pooling": "ReLU, masked maximum over non-padding token centers after same-padded Conv1D",
    "mean_pooling": "mean of non-padding token embeddings; zero vector for empty input",
    "paired_controls": "identical initial embeddings/head, batch-order seed, dropout RNG seed; separate CNN convolution initialization",
    "batch_size": 32, "optimizer": "Adam", "learning_rate": 0.001,
    "weight_decay": 0.0, "loss": "unweighted BCEWithLogitsLoss",
    "max_epochs": 20, "early_stopping_patience": 3,
    "checkpoint_selection": "minimum validation BCE; strict improvement, restore best checkpoint",
    "fixed_threshold": 0.5,
    "threshold_grid": [round(i / 100, 2) for i in range(5, 100, 5)],
    "threshold_selection": "maximum validation spam F1; ties prefer greater precision, then greater threshold",
    "demo_selection": "maximum validation spam F1 at frozen dev threshold; ties precision, lower dev BCE, model name, seed",
    "primary_comparison": "all paired seeds, fixed threshold 0.5; report each seed and mean/sample standard deviation",
    "device": "cpu", "cpu_threads": 2, "pretrained_embeddings": False,
    "test_policy": "All candidates/checkpoints/thresholds freeze before separate one-time held-out evaluation; never tune on test.",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def relative(path: Path) -> str:
    return path.resolve().relative_to(ROOT.resolve()).as_posix()


def project_path(value: str) -> Path:
    path = (ROOT / value).resolve()
    if not path.is_relative_to(ROOT.resolve()):
        raise ValueError("Frozen artifact paths must remain inside this project.")
    return path


def load_partition(name: str, *, frozen_selection: dict | None = None) -> tuple[list[dict], Path]:
    """Separate final interface: held-out data is forbidden without verified freeze."""
    if name not in {"train", "validation", "test"}:
        raise ValueError("Unknown partition.")
    if name == "test" and (frozen_selection is None or not frozen_selection.get("_verified")):
        raise ValueError("Test data requires a verified frozen-selection artifact.")
    path = ROOT / "data/processed" / f"{name}.csv"
    audit = json.loads((ROOT / "artifacts/data_audit.json").read_text(encoding="utf-8"))
    expected = audit["splits"][name]
    if sha256(path) != expected["sha256"]:
        raise RuntimeError(f"{name} no longer matches the preserved audited split.")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != expected["count"] or len({r["row_id"] for r in rows}) != len(rows):
        raise RuntimeError("Partition row count or uniqueness failed.")
    for row in rows:
        if row["label"] not in {"ham", "spam"} or hashlib.sha256(row["text"].encode()).hexdigest() != row["row_id"]:
            raise RuntimeError("Invalid label or normalized-text identity.")
    if dict(Counter(r["label"] for r in rows)) != expected["label_counts"]:
        raise RuntimeError("Partition class counts differ from audited stratified split.")
    return rows, path


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict:
    predictions = (probabilities >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "accuracy": float(accuracy_score(labels, predictions)),
        "spam_precision": float(precision_score(labels, predictions, zero_division=0)),
        "spam_recall": float(recall_score(labels, predictions, zero_division=0)),
        "spam_f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "confusion_matrix_order": "rows=true ham/spam, columns=predicted ham/spam",
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def choose_threshold(labels: np.ndarray, probabilities: np.ndarray) -> tuple[dict, list]:
    grid = [compute_metrics(labels, probabilities, threshold) for threshold in PROTOCOL["threshold_grid"]]
    return max(grid, key=lambda m: (m["spam_f1"], m["spam_precision"], m["threshold"])), grid


def make_loader(x: torch.Tensor, labels: torch.Tensor, *, seed: int, shuffle: bool = False) -> DataLoader:
    return DataLoader(TensorDataset(x, labels), batch_size=PROTOCOL["batch_size"],
                      shuffle=shuffle, generator=torch.Generator().manual_seed(seed), num_workers=0)


@torch.no_grad()
def evaluate(model, loader) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    criterion = nn.BCEWithLogitsLoss(reduction="sum")
    loss_sum, count, labels_all, probabilities = 0.0, 0, [], []
    for tokens, labels in loader:
        logits = model(tokens)
        loss_sum += float(criterion(logits, labels))
        count += len(labels)
        labels_all.append(labels.numpy())
        probabilities.append(logits.sigmoid().numpy())
    return loss_sum / count, np.concatenate(labels_all).astype(int), np.concatenate(probabilities)


def write_predictions(path: Path, rows: list[dict], labels, probabilities, threshold: float) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["row_id", "true_label", "spam_probability",
                                                   "predicted_at_0.5", "predicted_at_selected_threshold"])
        writer.writeheader()
        for row, label, probability in zip(rows, labels, probabilities):
            writer.writerow({"row_id": row["row_id"], "true_label": int(label),
                             "spam_probability": float(probability),
                             "predicted_at_0.5": int(probability >= 0.5),
                             "predicted_at_selected_threshold": int(probability >= threshold)})


def save_learning_curve(path: Path, history: list[dict], best_epoch: int, title: str) -> None:
    with path.with_suffix(".csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    epochs = [h["epoch"] for h in history]
    axes[0].plot(epochs, [h["training_loss"] for h in history], label="Training (online, dropout on)")
    axes[0].plot(epochs, [h["validation_loss"] for h in history], label="Validation (eval)")
    axes[0].axvline(best_epoch, color="gray", linestyle="--", label="Best checkpoint")
    axes[0].set(xlabel="Epoch", ylabel="Binary cross-entropy", title="Early stopping by dev loss")
    axes[0].legend(fontsize=7, frameon=False)
    axes[1].plot(epochs, [h["validation_spam_f1_at_0.5"] for h in history], color="#007f73")
    axes[1].set(xlabel="Epoch", ylabel="Spam F1", title="Validation, threshold 0.5", ylim=(0, 1.02))
    for ax in axes:
        ax.grid(alpha=0.2)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path.with_suffix(".png"), dpi=160)
    plt.close(fig)


def train_one(model, model_type: str, seed: int, vocabulary: dict, data: dict, pairing: dict) -> dict:
    run_out = OUT / model_type / f"seed_{seed}"
    model_out = MODEL_OUT / model_type / f"seed_{seed}"
    run_out.mkdir(parents=True, exist_ok=False)
    model_out.mkdir(parents=True, exist_ok=False)
    config = {**PROTOCOL, "model_type": model_type, "seed": seed, "paired_initialization": pairing}
    write_json(run_out / "config.json", config)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed + 10_000)  # Equal dropout RNG stream for both paired architectures.
    train_loader = make_loader(data["train"]["x"], data["train"]["y"], seed=seed, shuffle=True)
    evaluation_loaders = {name: make_loader(d["x"], d["y"], seed=seed) for name, d in data.items()}
    optimizer = torch.optim.Adam(model.parameters(), lr=PROTOCOL["learning_rate"],
                                  weight_decay=PROTOCOL["weight_decay"])
    criterion = nn.BCEWithLogitsLoss()
    history, best_loss, best_epoch, stale = [], float("inf"), 0, 0
    started_at, started = utc_now(), time.perf_counter()
    checkpoint_path = model_out / "best_checkpoint.pt"
    for epoch in range(1, PROTOCOL["max_epochs"] + 1):
        epoch_started = time.perf_counter()
        model.train()
        loss_sum, count = 0.0, 0
        for tokens, labels in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(tokens), labels)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss.")
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(labels)
            count += len(labels)
        dev_loss, dev_labels, dev_probabilities = evaluate(model, evaluation_loaders["validation"])
        fixed = compute_metrics(dev_labels, dev_probabilities, 0.5)
        record = {"epoch": epoch, "training_loss": loss_sum / count, "validation_loss": dev_loss,
                  "validation_spam_f1_at_0.5": fixed["spam_f1"],
                  "validation_spam_precision_at_0.5": fixed["spam_precision"],
                  "validation_spam_recall_at_0.5": fixed["spam_recall"],
                  "epoch_seconds": time.perf_counter() - epoch_started}
        history.append(record)
        print(json.dumps({"model_type": model_type, "seed": seed, **record}), flush=True)
        if dev_loss < best_loss:
            best_loss, best_epoch, stale = dev_loss, epoch, 0
            torch.save({"format": "g22_final_classifier_v1", "state_dict": model.state_dict(),
                        "model_type": model_type, "model_config": MODEL_CONFIG,
                        "seed": seed, "vocabulary": vocabulary, "max_length": PROTOCOL["max_length"],
                        "best_epoch": best_epoch, "validation_loss": best_loss,
                        "training_config": config}, checkpoint_path)
        else:
            stale += 1
            if stale >= PROTOCOL["early_stopping_patience"]:
                break
    model, _, checkpoint_metadata = load_final_checkpoint(checkpoint_path)
    dev_loss, dev_labels, dev_probabilities = evaluate(model, evaluation_loaders["validation"])
    chosen, threshold_grid = choose_threshold(dev_labels, dev_probabilities)
    write_json(run_out / "threshold_grid.json", threshold_grid)
    metrics = {"status": "completed", "model_type": model_type, "seed": seed,
               "started_at_utc": started_at, "finished_at_utc": utc_now(),
               "elapsed_seconds": time.perf_counter() - started, "partitions_read": ["train", "validation"],
               "test_evaluated": False, "epochs_completed": len(history), "best_epoch": best_epoch,
               "early_stopped": stale >= PROTOCOL["early_stopping_patience"],
               "best_validation_loss": dev_loss,
               "model_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
               "trainable_parameter_count": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
               "vocabulary_size_including_special_tokens": len(vocabulary),
               "paired_initialization": pairing,
               "input_sha256": {name: d["sha256"] for name, d in data.items()},
               "data_statistics": {name: d["stats"] for name, d in data.items()},
               "checkpoint": relative(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
               "state_dict_sha256": tensor_state_hash(model),
               "interpretation": "Validation selected checkpoint and threshold; selected-threshold dev metrics are tuning-optimistic. Encoder comparison changes convolution AND pooling."}
    for name, loader in evaluation_loaders.items():
        loss, labels, probabilities = evaluate(model, loader)
        metrics[name + "_loss"] = loss
        metrics[name + "_fixed_threshold"] = compute_metrics(labels, probabilities, 0.5)
        metrics[name + "_selected_threshold"] = compute_metrics(labels, probabilities, chosen["threshold"])
        write_predictions(run_out / f"{name}_predictions.csv", data[name]["rows"], labels, probabilities, chosen["threshold"])
    write_json(run_out / "metrics.json", metrics)
    write_json(run_out / "checkpoint_metadata.json", {
        "checkpoint": relative(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
        "state_dict_sha256": metrics["state_dict_sha256"], "vocabulary": "models/final/vocab.json",
        "vocabulary_sha256": sha256(MODEL_OUT / "vocab.json"),
        "model_type": model_type, "seed": seed, "model_parameter_count": metrics["model_parameter_count"],
        "best_epoch": best_epoch, "validation_loss": dev_loss, "fixed_threshold": 0.5,
        "validation_selected_threshold": chosen["threshold"],
        "loader": "src.final_models.load_final_checkpoint(path) -> (eval_model, vocabulary, metadata)",
        "optimizer_state_stored": False, "model_config": MODEL_CONFIG,
    })
    save_learning_curve(run_out / "learning_curve", history, best_epoch, f"{model_type.upper()} encoder, seed {seed}")
    return metrics


def summarize_runs(runs: list[dict], partition: str) -> dict:
    aggregate = {}
    for model_type in ("mean", "cnn"):
        group = [run for run in runs if run["model_type"] == model_type]
        aggregate[model_type] = {"seeds": [run["seed"] for run in group], "n_runs": len(group)}
        for policy in ("fixed_threshold", "selected_threshold"):
            aggregate[model_type][policy] = {}
            for metric in ("accuracy", "spam_precision", "spam_recall", "spam_f1", "roc_auc", "average_precision"):
                values = [run[f"{partition}_{policy}"][metric] for run in group]
                aggregate[model_type][policy][metric] = {
                    "mean": statistics.mean(values),
                    "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
                    "values": values,
                }
    deltas = []
    for seed in sorted({run["seed"] for run in runs}):
        pair = {run["model_type"]: run for run in runs if run["seed"] == seed}
        deltas.append({"seed": seed, "cnn_minus_mean_spam_f1_at_0.5":
                       pair["cnn"][f"{partition}_fixed_threshold"]["spam_f1"] -
                       pair["mean"][f"{partition}_fixed_threshold"]["spam_f1"]})
    return {"by_model": aggregate, "paired_deltas": deltas,
            "standard_deviation_note": "Sample SD across initialization seeds on one fixed split; not uncertainty across datasets or splits."}


def source_hashes() -> dict:
    return {"src/final_models.py": sha256(ROOT / "src/final_models.py"),
            "src/train_final.py": sha256(Path(__file__))}


def train(seeds: list[int]) -> None:
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError("Provide distinct seeds.")
    if (OUT / "protocol.json").exists() or (OUT / "frozen_selection.json").exists():
        raise RuntimeError("Final experiment already started/completed. Existing artifacts are protected.")
    for seed in seeds:
        for model_type in ("mean", "cnn"):
            if (OUT / model_type / f"seed_{seed}").exists() or (MODEL_OUT / model_type / f"seed_{seed}").exists():
                raise RuntimeError("A candidate output directory already exists; no implicit overwrite.")
    torch.set_num_threads(PROTOCOL["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    rows_and_paths = {name: load_partition(name) for name in ("train", "validation")}
    if {r["row_id"] for r in rows_and_paths["train"][0]} & {r["row_id"] for r in rows_and_paths["validation"][0]}:
        raise RuntimeError("Train/validation leakage.")
    vocabulary = build_vocab([r["text"] for r in rows_and_paths["train"][0]],
                             PROTOCOL["max_vocab_including_special_tokens"], PROTOCOL["min_token_frequency"])
    MODEL_OUT.mkdir(parents=True, exist_ok=True)
    if (MODEL_OUT / "vocab.json").exists():
        existing_vocab = json.loads((MODEL_OUT / "vocab.json").read_text(encoding="utf-8"))
        if existing_vocab != vocabulary:
            raise RuntimeError("Existing final vocabulary differs; do not overwrite.")
    else:
        write_json(MODEL_OUT / "vocab.json", vocabulary)
    data = {}
    for name, (rows, path) in rows_and_paths.items():
        texts = [r["text"] for r in rows]
        x = encode_texts(texts, vocabulary, PROTOCOL["max_length"])
        y = torch.tensor([int(r["label"] == "spam") for r in rows], dtype=torch.float32)
        data[name] = {"rows": rows, "x": x, "y": y, "sha256": sha256(path),
                      "stats": {**encoding_statistics(texts, x), "ham_rows": int(y.eq(0).sum()), "spam_rows": int(y.eq(1).sum())}}
    write_json(OUT / "protocol.json", {**PROTOCOL, "seeds": seeds, "frozen_at_utc": utc_now(),
                                      "source_sha256": source_hashes(),
                                      "input_sha256": {name: d["sha256"] for name, d in data.items()},
                                      "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                                                      "numpy": np.__version__, "sklearn": sklearn.__version__, "platform": platform.platform()}})
    results, pairing_checks = [], []
    for seed in seeds:
        models, pairing = make_paired_models(len(vocabulary), seed)
        pairing_checks.append(pairing)
        for model_type in ("mean", "cnn"):
            results.append(train_one(models[model_type], model_type, seed, vocabulary, data, pairing))
    write_json(OUT / "paired_initialization.json", pairing_checks)
    summary = {"status": "completed_train_validation", "test_evaluated": False,
               "seeds": seeds, "runs": results,
               "train": summarize_runs(results, "train"), "validation": summarize_runs(results, "validation")}
    write_json(OUT / "summary.json", summary)
    ranked = sorted(results, key=lambda r: (-r["validation_selected_threshold"]["spam_f1"],
                                            -r["validation_selected_threshold"]["spam_precision"],
                                            r["best_validation_loss"], r["model_type"], r["seed"]))
    selected = ranked[0]
    candidates = [{"model_type": r["model_type"], "seed": r["seed"],
                   "checkpoint": r["checkpoint"], "checkpoint_sha256": r["checkpoint_sha256"],
                   "fixed_threshold": 0.5,
                   "selected_threshold": r["validation_selected_threshold"]["threshold"],
                   "validation_selected_f1": r["validation_selected_threshold"]["spam_f1"],
                   "validation_selected_precision": r["validation_selected_threshold"]["spam_precision"],
                   "validation_fixed_f1": r["validation_fixed_threshold"]["spam_f1"],
                   "validation_loss": r["best_validation_loss"],
                   "run_artifacts": f"artifacts/final/classification/{r['model_type']}/seed_{r['seed']}"}
                  for r in results]
    frozen = {"format": "g22_final_frozen_selection_v1", "status": "frozen_before_test",
              "frozen_at_utc": utc_now(), "test_evaluated_at_freeze": False,
              "protocol": relative(OUT / "protocol.json"), "protocol_sha256": sha256(OUT / "protocol.json"),
              "source_sha256": source_hashes(), "audit_sha256": sha256(ROOT / "artifacts/data_audit.json"),
              "vocabulary": "models/final/vocab.json", "vocabulary_sha256": sha256(MODEL_OUT / "vocab.json"),
              "candidates": candidates,
              "selected_for_demo": {"model_type": selected["model_type"], "seed": selected["seed"],
                                     "checkpoint": selected["checkpoint"],
                                     "threshold": selected["validation_selected_threshold"]["threshold"]},
              "test_evaluation_scope": "Evaluate every frozen candidate once at fixed0.5 and its frozen dev threshold; no test-based selection.",
              "selection_rule": PROTOCOL["demo_selection"]}
    freeze_path = OUT / "frozen_selection.json"
    write_json(freeze_path, frozen)
    freeze_path.with_suffix(".sha256").write_text(sha256(freeze_path) + "\n", encoding="ascii")
    print(json.dumps({"status": summary["status"], "frozen_selection": relative(freeze_path),
                      "selected_for_demo": frozen["selected_for_demo"], "validation": summary["validation"]}, indent=2), flush=True)


def verify_frozen_selection(path: Path) -> dict:
    if not path.exists() or not path.with_suffix(".sha256").exists():
        raise ValueError("A complete frozen selection and digest are required before test access.")
    if sha256(path) != path.with_suffix(".sha256").read_text(encoding="ascii").strip():
        raise RuntimeError("Frozen selection digest mismatch.")
    frozen = json.loads(path.read_text(encoding="utf-8"))
    if frozen.get("format") != "g22_final_frozen_selection_v1" or frozen.get("status") != "frozen_before_test":
        raise ValueError("Selection is not frozen.")
    checks = {frozen["protocol"]: frozen["protocol_sha256"], frozen["vocabulary"]: frozen["vocabulary_sha256"],
              "artifacts/data_audit.json": frozen["audit_sha256"], **frozen["source_sha256"]}
    for candidate in frozen["candidates"]:
        checks[candidate["checkpoint"]] = candidate["checkpoint_sha256"]
        if not (0 <= candidate["selected_threshold"] <= 1 and candidate["fixed_threshold"] == 0.5):
            raise ValueError("Invalid frozen threshold.")
    if not frozen["candidates"]:
        raise ValueError("Frozen candidate set is empty.")
    for name, expected in checks.items():
        if sha256(project_path(name)) != expected:
            raise RuntimeError(f"Frozen dependency changed: {name}")
    frozen["_verified"] = True
    return frozen


def evaluate_test(selection_path: Path) -> None:
    if not selection_path.is_absolute():
        selection_path = ROOT / selection_path
    frozen = verify_frozen_selection(selection_path)
    output = OUT / "test_evaluation"
    if output.exists():
        raise RuntimeError("Held-out evaluation already started/completed; no overwrite or retuning.")
    torch.set_num_threads(PROTOCOL["cpu_threads"])
    torch.use_deterministic_algorithms(True)
    # Start receipt is written before reading held-out rows. An interrupted run
    # requires deliberate recovery rather than silently repeating test access.
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"started_at_utc": utc_now(), "selection_sha256": sha256(selection_path),
               "selection": relative(selection_path), "policy": "all frozen candidates; no optimization or threshold selection"}
    write_json(output / "evaluation_started.json", receipt)
    rows, test_path = load_partition("test", frozen_selection=frozen)
    labels_tensor = torch.tensor([int(r["label"] == "spam") for r in rows], dtype=torch.float32)
    results = []
    for candidate in frozen["candidates"]:
        model, vocabulary, metadata = load_final_checkpoint(project_path(candidate["checkpoint"]))
        x = encode_texts([r["text"] for r in rows], vocabulary, metadata["max_length"])
        loss, labels, probabilities = evaluate(model, make_loader(x, labels_tensor, seed=candidate["seed"]))
        run = {"model_type": candidate["model_type"], "seed": candidate["seed"],
               "test_loss": loss, "test_rows": len(rows), "test_sha256": sha256(test_path),
               "checkpoint_sha256": candidate["checkpoint_sha256"],
               "model_parameter_count": sum(parameter.numel() for parameter in model.parameters()),
               "test_fixed_threshold": compute_metrics(labels, probabilities, candidate["fixed_threshold"]),
               "test_selected_threshold": compute_metrics(labels, probabilities, candidate["selected_threshold"])}
        run_out = output / candidate["model_type"] / f"seed_{candidate['seed']}"
        run_out.mkdir(parents=True, exist_ok=False)
        write_json(run_out / "metrics.json", run)
        write_predictions(run_out / "test_predictions.csv", rows, labels, probabilities, candidate["selected_threshold"])
        results.append(run)
        print(json.dumps(run), flush=True)
    summary = {**receipt, "finished_at_utc": utc_now(), "status": "completed", "test_evaluated": True,
               "test_sha256": sha256(test_path), "runs": results, "test": summarize_runs(results, "test"),
               "selected_for_demo": frozen["selected_for_demo"],
               "interpretation": "One fixed audited holdout, evaluated only after freeze. Seed SD is not a confidence interval; no test-based tuning."}
    write_json(output / "summary.json", summary)
    print(json.dumps({"status": "completed", "test": summary["test"]}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="Train/develop all paired candidates without test access")
    training.add_argument("--seeds", nargs="+", type=int, default=[539, 540, 541])
    testing = commands.add_parser("evaluate-test", help="One-time test evaluation with verified frozen artifacts")
    testing.add_argument("--selection", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "train":
        train(args.seeds)
    else:
        evaluate_test(args.selection)


if __name__ == "__main__":
    main()
