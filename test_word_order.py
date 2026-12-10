"""Run from the repository root: python test_word_order.py

Reverse the retained token IDs on archived validation SMS. Report sensitivity
at each checkpoint's selected threshold. Reversals are artificial inputs.
"""
import csv
import io
import json
from pathlib import Path
from zipfile import ZipFile

import torch

from src.final_models import encode_texts, load_final_checkpoint

ROOT = Path(__file__).resolve().parent


def validation_rows():
    with ZipFile(ROOT / "pilot_artifacts.zip") as archive:
        with archive.open("data/processed/validation.csv") as data:
            return list(csv.DictReader(io.TextIOWrapper(data, encoding="utf-8")))


@torch.inference_mode()
def compare_run(rows, encoder, seed):
    run = ROOT / "artifacts/final/classification" / encoder / f"seed_{seed}"
    settings = json.loads((run / "checkpoint_metadata.json").read_text())
    model, vocab, metadata = load_final_checkpoint(ROOT / settings["checkpoint"])
    threshold = settings["validation_selected_threshold"]
    tokens = encode_texts([row["text"] for row in rows], vocab, metadata["max_length"])
    reversed_tokens = tokens.clone()
    for original, changed in zip(tokens, reversed_tokens):
        length = int(original.count_nonzero())
        changed[:length] = original[:length].flip(0)

    def score(inputs):
        return torch.cat([model(batch).sigmoid() for batch in inputs.split(64)])

    before, after = score(tokens), score(reversed_tokens)
    with (run / "validation_predictions.csv").open(newline="") as data:
        saved = {row["row_id"]: float(row["spam_probability"]) for row in csv.DictReader(data)}
    expected = torch.tensor([saved[row["row_id"]] for row in rows])
    torch.testing.assert_close(before, expected, atol=1e-5, rtol=1e-5)
    if encoder == "mean":
        torch.testing.assert_close(before, after, atol=1e-5, rtol=1e-5)

    delta = (after - before).abs()
    for label in ("spam", "ham"):
        mask = torch.tensor([row["label"] == label for row in rows])
        was_spam, now_spam = before[mask] >= threshold, after[mask] >= threshold
        lost = int((was_spam & ~now_spam).sum())
        gained = int((~was_spam & now_spam).sum())
        print(f"{encoder:5} {seed}  {label:4} {int(mask.sum()):4}   "
              f"{float(delta[mask].mean()):.5f}       {lost:4}        {gained:4}")


def test_word_order():
    rows = validation_rows()
    print("Model Seed  Class    N   Mean |Δp|   Spam→ham    Ham→spam")
    for encoder in ("mean", "cnn"):
        for seed in (539, 540, 541):
            compare_run(rows, encoder, seed)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_word_order()
