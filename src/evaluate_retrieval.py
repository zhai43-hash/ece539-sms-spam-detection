"""Development retrieval diagnostics; separate held-out run requires a frozen system.

python -m src.evaluate_retrieval
python -m src.evaluate_retrieval --partition test \
  --freeze-manifest artifacts/final/frozen_system.json --output-dir artifacts/final/retrieval_test

Label agreement is a diagnostic, NOT human relevance ground truth. The fixed
20-query development set deliberately includes errors and is not representative.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from .data_interface import load_partition
    from .retrieval import ROOT, DEFAULT_INDEX_DIR, SimilarMessageRetriever, sha256_file, write_json
except ImportError:
    from data_interface import load_partition
    from retrieval import ROOT, DEFAULT_INDEX_DIR, SimilarMessageRetriever, sha256_file, write_json

DEFAULT_OUTPUT = ROOT / "artifacts" / "retrieval_eval"


def load_evaluation_rows(partition: str, index_dir: Path, freeze_manifest: Path | None) -> tuple[list[dict], dict | None]:
    if partition == "validation":
        return load_partition("validation"), None
    if partition != "test":
        raise ValueError("Evaluation partition must be validation or test.")
    # All checks precede opening the held-out CSV. This is deliberately separate
    # from the ordinary data interface, which continues to reject test access.
    if freeze_manifest is None:
        raise ValueError("Held-out retrieval evaluation requires --freeze-manifest.")
    frozen = json.loads(Path(freeze_manifest).read_text(encoding="utf-8"))
    if frozen.get("frozen") is not True:
        raise ValueError("System is not frozen; held-out access refused.")
    current = sha256_file(Path(index_dir) / "manifest.json")
    if frozen.get("retrieval_manifest_sha256") != current:
        raise ValueError("Retrieval index differs from the frozen system; held-out access refused.")
    path = ROOT / "data" / "processed" / "test.csv"
    audit = json.loads((ROOT / "artifacts" / "data_audit.json").read_text(encoding="utf-8"))
    if sha256_file(path) != audit["splits"]["test"]["sha256"]:
        raise ValueError("Held-out CSV checksum mismatch.")
    with path.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != audit["splits"]["test"]["count"] or len({r["row_id"] for r in rows}) != len(rows):
        raise ValueError("Held-out row count/identity mismatch.")
    for row in rows:
        if row["label"] not in {"ham", "spam"} or hashlib.sha256(row["text"].encode()).hexdigest() != row["row_id"]:
            raise ValueError("Invalid held-out row.")
    return rows, {"path": str(freeze_manifest), "sha256": sha256_file(freeze_manifest),
                  "retrieval_manifest_sha256": current}


def diagnostic_metrics(records: list[dict], field: str) -> dict:
    covered, complete, fractions = 0, 0, []
    per_class = {label: {"queries": 0, "covered": 0, "agreements": []} for label in ("ham", "spam")}
    for record in records:
        label = record["true_label"]
        refs = record[field]
        per_class[label]["queries"] += 1
        if refs:
            covered += 1
            complete += int(len(refs) == 3)
            agreement = sum(ref["label"] == label for ref in refs) / len(refs)
            fractions.append(agreement)
            per_class[label]["covered"] += 1
            per_class[label]["agreements"].append(agreement)
    by_class = {}
    for label, values in per_class.items():
        by_class[label] = {
            "queries": values["queries"], "covered_queries": values["covered"],
            "coverage": values["covered"] / values["queries"] if values["queries"] else None,
            "mean_label_agreement_given_coverage": float(np.mean(values["agreements"])) if values["agreements"] else None,
        }
    return {"queries": len(records), "covered_queries": covered,
            "coverage": covered / len(records) if records else None,
            "queries_with_three_references": complete,
            "three_reference_coverage": complete / len(records) if records else None,
            "mean_label_agreement_given_coverage": float(np.mean(fractions)) if fractions else None,
            "definition": "Per covered query: same-label references / returned references; average over covered queries. Not relevance accuracy.",
            "by_true_class": by_class}


def select_fixed_dev20(rows: list[dict], cnn_predictions: dict, baseline_predictions: dict) -> list[dict]:
    """Fixed diagnostic strata, ordered by stable row hash; no retrieval tuning."""
    strata = {name: [] for name in ("cnn_false_negative_spam", "cnn_correct_spam",
                                    "baseline_false_positive_ham", "both_correct_ham")}
    for row in sorted(rows, key=lambda r: r["row_id"]):
        rid = row["row_id"]
        cnn = int(cnn_predictions[rid]["predicted_at_0.5"])
        baseline = int(float(baseline_predictions[rid]["spam_probability"]) >= 0.5)
        if row["label"] == "spam":
            strata["cnn_false_negative_spam" if cnn == 0 else "cnn_correct_spam"].append(row)
        elif baseline == 1:
            strata["baseline_false_positive_ham"].append(row)
        elif cnn == 0:
            strata["both_correct_ham"].append(row)
    if any(len(values) < 5 for values in strata.values()):
        raise ValueError("The declared 4 x 5 fixed development strata are unavailable.")
    return [{"row_id": row["row_id"], "stratum": name, "true_label": row["label"]}
            for name, values in strata.items() for row in values[:5]]


def read_predictions(path: Path) -> dict:
    with path.open(encoding="utf-8", newline="") as handle:
        return {row["row_id"]: row for row in csv.DictReader(handle)}


def evaluate(partition: str = "validation", index_dir: Path = DEFAULT_INDEX_DIR,
             output_dir: Path = DEFAULT_OUTPUT, freeze_manifest: Path | None = None,
             batch_size: int = 32, overwrite: bool = False) -> dict:
    output_dir = Path(output_dir)
    if (output_dir / "metrics.json").exists():
        if partition == "test" or not overwrite:
            raise FileExistsError("Evaluation already exists; test results are never overwritten by this command.")
    if partition == "test" and output_dir.resolve() == DEFAULT_OUTPUT.resolve():
        raise ValueError("Use a separate --output-dir for held-out evaluation.")
    started_at = datetime.now(timezone.utc).isoformat()
    rows, freeze = load_evaluation_rows(partition, Path(index_dir), freeze_manifest)
    start = time.perf_counter()
    retriever = SimilarMessageRetriever.load(index_dir)
    index_load_seconds = time.perf_counter() - start
    encoder_load_seconds = retriever.warmup()
    import torch
    # Exclude both deserialization and the first model execution from warm latency.
    retriever.retrieve("hello how are you")
    start = time.perf_counter()
    results = retriever.retrieve_many([row["text"] for row in rows], batch_size=batch_size)
    batch_seconds = time.perf_counter() - start
    records = [{"row_id": row["row_id"], "true_label": row["label"], "query_text": row["text"], **result}
               for row, result in zip(rows, results)]
    training_ids = {ref["row_id"] for ref in retriever.references}
    if training_ids.intersection(row["row_id"] for row in rows):
        raise ValueError("Evaluation queries overlap training references.")
    selected = None
    selection_metadata = None
    if partition == "validation":
        cnn_path = ROOT / "artifacts" / "cnn_pilot" / "validation_predictions.csv"
        base_path = ROOT / "artifacts" / "baseline_validation_predictions.csv"
        selected = select_fixed_dev20(rows, read_predictions(cnn_path), read_predictions(base_path))
        selection_metadata = {
            "selection_rule": "Five smallest row hashes from each of four disjoint pilot-error strata, fixed before retrieval comparison.",
            "prediction_protocol": "Archived pilot CNN and baseline, both at threshold 0.5; no retrieval results used to select queries.",
            "cnn_predictions_sha256": sha256_file(cnn_path), "baseline_predictions_sha256": sha256_file(base_path),
            "validation_csv_sha256": sha256_file(ROOT / "data" / "processed" / "validation.csv"),
            "queries": selected,
        }
        existing = output_dir / "fixed_dev20.json"
        if existing.exists() and json.loads(existing.read_text(encoding="utf-8")) != selection_metadata:
            raise ValueError("Fixed dev20 selection changed; preserve the original selection.")
    lookup = {r["row_id"]: r for r in records}
    latency_rows = [lookup[s["row_id"]] for s in selected] if selected else records[:20]
    timings = []
    for record in latency_rows:
        result = retriever.retrieve(record["query_text"])
        timings.append(result["latency"]["total_seconds"])
    summary = {
        "schema_version": 1, "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(), "partition": partition,
        "test_evaluated": partition == "test", "freeze": freeze,
        "purpose": "Retrieval diagnostics only. Labels are NOT relevance judgments; no relevance benchmark or precision@3 claim.",
        "query_count": len(rows), "query_class_counts": dict(Counter(r["label"] for r in rows)),
        "query_csv_sha256": sha256_file(ROOT / "data" / "processed" / f"{partition}.csv"),
        "reference_partition": "train", "reference_count": len(training_ids), "train_query_overlap": 0,
        "index_provenance": retriever.provenance,
        "lexical_top3": diagnostic_metrics(records, "lexical_top3"),
        "reranked_top3": diagnostic_metrics(records, "reranked_top3"),
        "latency": {"device": "cpu", "cpu_threads": torch.get_num_threads(), "index_load_seconds": index_load_seconds,
                    "encoder_load_seconds": encoder_load_seconds,
                    "full_partition_batch_seconds": batch_seconds, "encoding_batch_size": batch_size,
                    "amortized_batch_seconds_per_query": batch_seconds / len(rows),
                    "warm_single_query_count": len(timings), "warm_single_query_mean_seconds": float(np.mean(timings)),
                    "warm_single_query_median_seconds": float(np.median(timings)),
                    "warm_single_query_p95_seconds": float(np.quantile(timings, .95)),
                    "warm_scope": "TF-IDF lookup + MiniLM query encoding + cosine rerank; excludes index/model load and warmup. No query embedding cache.",
                    "caveat": "Local CPU timing; batched amortized time is not interactive latency or a hardware-independent guarantee."},
        "python": platform.python_version(),
    }
    if selected:
        selected_records = [{"stratum": s["stratum"], **lookup[s["row_id"]]} for s in selected]
        summary["fixed_dev20"] = {
            "queries": len(selected_records), "class_counts": dict(Counter(r["true_label"] for r in selected_records)),
            "stratum_counts": dict(Counter(r["stratum"] for r in selected_records)),
            "lexical_top3": diagnostic_metrics(selected_records, "lexical_top3"),
            "reranked_top3": diagnostic_metrics(selected_records, "reranked_top3"),
            "caveat": "Deliberately error-enriched diagnostic subset; not a population estimate.",
        }
        write_json(output_dir / "fixed_dev20.json", selection_metadata)
        write_json(output_dir / "fixed_dev20_results.json", selected_records)
        review_path = output_dir / "fixed_dev20_qualitative_review.json"
        if not review_path.exists():
            write_json(review_path, {
                "status": "pending qualitative review", "reviewer": None,
                "instructions": "Read query/reference text; record useful/misleading/mixed/none and evidence. Same label alone does not establish semantic relevance. Preserve row IDs; mark AI-assisted review explicitly.",
                "queries": [{"row_id": r["row_id"], "stratum": r["stratum"], "query_text": r["query_text"],
                             "assessment": None, "evidence": None,
                             "useful_reference_ids": [], "misleading_reference_ids": []} for r in selected_records],
            })
    write_json(output_dir / "query_results.json", records)
    write_json(output_dir / "metrics.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partition", choices=("validation", "test"), default="validation")
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--freeze-manifest", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.partition, args.index_dir, args.output_dir, args.freeze_manifest,
                             args.batch_size, args.overwrite), indent=2))


if __name__ == "__main__":
    main()
