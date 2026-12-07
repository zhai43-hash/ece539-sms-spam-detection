"""Record two actual development-set executions of the frozen demo.

Cases are a correctly classified spam and an error, selected by stable row hash.
This diagnostic never reads the held-out test CSV.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import torch

from demo import SMSDemo
from .data_interface import ROOT, load_partition
from .final_models import encode_texts, masked_max_pool, masked_mean_pool
from .train_final import write_json


def main():
    demo = SMSDemo()
    config = demo.config
    predictions_path = ROOT / f"artifacts/final/classification/{config['model']}/seed_{config['seed']}/validation_predictions.csv"
    with predictions_path.open(encoding="utf-8", newline="") as handle:
        predictions = {row["row_id"]: row for row in csv.DictReader(handle)}
    rows = sorted(load_partition("validation"), key=lambda row: row["row_id"])
    correct = [r for r in rows if r["label"] == "spam" and int(predictions[r["row_id"]]["predicted_at_selected_threshold"]) == 1]
    errors = [r for r in rows if int(predictions[r["row_id"]]["predicted_at_selected_threshold"]) != int(r["label"] == "spam")]
    traces = []
    for kind, row in (("correct_spam", correct[0]), ("classification_error", errors[0])):
        result = demo.analyze(row["text"])
        x = encode_texts([row["text"]], demo.vocab)
        with torch.inference_mode():
            valid = x.ne(0)
            embedded = demo.model.embedding(x)
            if demo.model.conv is None:
                encoded = embedded
                pooled = masked_mean_pool(embedded, valid)
            else:
                encoded = demo.model.conv(embedded.transpose(1, 2)).relu()
                pooled = masked_max_pool(encoded, valid)
            hidden = demo.model.head[1](demo.model.head[0](pooled))
            logit = demo.model.head[3](demo.model.head[2](hidden))
        if abs(float(logit.item()) - result["classification"]["logit"]) > 1e-6:
            raise RuntimeError("Traced path does not reproduce model inference.")
        trace = {
            "case": kind, "partition": "validation", "row_id": row["row_id"], "true_label": row["label"],
            "selection": "Smallest row_id in the named frozen-classifier outcome stratum; development diagnostic, not an unbiased sample.",
            "shapes": {"token_ids": list(x.shape), "embedding": list(embedded.shape),
                       "encoder_features": list(encoded.shape), "pooled": list(pooled.shape),
                       "head_hidden": list(hidden.shape), "logit": list(logit.shape)},
            "first_8_token_ids": x[0, :8].tolist(),
            "padding_count": int(x.eq(0).sum()),
            "result": result,
        }
        traces.append(trace)
    output = ROOT / "artifacts/final/demo_traces.json"
    write_json(output, {"classifier_config": config, "cases": traces})
    print(json.dumps({"output": str(output), "cases": [{"case": t["case"], "row_id": t["row_id"],
                       "text": t["result"]["input"], "classification": t["result"]["classification"],
                       "shapes": t["shapes"]} for t in traces]}, indent=2))


if __name__ == "__main__":
    main()
