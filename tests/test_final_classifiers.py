"""Invariants that protect the matched comparison and held-out data boundary."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from src.final_models import (MODEL_CONFIG, SMSClassifier, build_vocab, encode_texts,
                              load_final_checkpoint, make_paired_models,
                              masked_max_pool, masked_mean_pool, tensor_state_hash)
from src.train_final import evaluate_test, load_partition


class FinalClassifierTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_pairing_is_exact_but_parameters_are_independent(self):
        models, receipt = make_paired_models(12, 539)
        self.assertTrue(receipt["paired_embedding_identical"])
        self.assertTrue(receipt["paired_head_identical"])
        self.assertEqual(tensor_state_hash(models["mean"].head), tensor_state_hash(models["cnn"].head))
        self.assertNotEqual(models["mean"].embedding.weight.data_ptr(), models["cnn"].embedding.weight.data_ptr())
        with torch.no_grad():
            models["mean"].embedding.weight[2, 0] += 1
        self.assertNotEqual(tensor_state_hash(models["mean"].embedding), tensor_state_hash(models["cnn"].embedding))

    def test_padding_cannot_change_predictions_and_empty_inputs_are_finite(self):
        models, _ = make_paired_models(12, 539)
        with torch.no_grad():
            for model in models.values():
                model.eval()
                short = model(torch.tensor([[2, 3, 4, 0]]))
                padded = model(torch.tensor([[2, 3, 4, 0, 0, 0, 0]]))
                self.assertTrue(torch.allclose(short, padded, atol=1e-6))
                self.assertTrue(torch.isfinite(model(torch.zeros((2, 5), dtype=torch.long))).all())

    def test_pooling_excludes_padding_and_empty_rows(self):
        valid = torch.tensor([[True, True, False], [False, False, False]])
        features = torch.tensor([[[2.0, 4.0, 999.0]], [[99.0, 99.0, 99.0]]])
        self.assertTrue(torch.equal(masked_max_pool(features, valid), torch.tensor([[4.0], [0.0]])))
        self.assertTrue(torch.equal(masked_mean_pool(features.transpose(1, 2), valid), torch.tensor([[3.0], [0.0]])))

    def test_vocabulary_cap_unknown_and_truncation(self):
        vocab = build_vocab(["Known known twice twice rare"], max_vocab=3, min_frequency=2)
        self.assertEqual(vocab, {"<PAD>": 0, "<UNK>": 1, "known": 2})
        encoded = encode_texts(["KNOWN heldout twice", "!!!"], vocab, max_length=2)
        self.assertTrue(torch.equal(encoded, torch.tensor([[2, 1], [0, 0]])))

    def test_unfrozen_test_request_fails_before_reading_any_file(self):
        with patch.object(Path, "read_bytes", side_effect=AssertionError("must not read a file")):
            with self.assertRaises(ValueError):
                load_partition("test")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                evaluate_test(Path(directory) / "missing_selection.json")

    def test_portable_checkpoint_roundtrip_preserves_outputs(self):
        model = SMSClassifier(3, "cnn").eval()
        tokens = torch.tensor([[2, 1, 0]])
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "best.pt"
            torch.save({"format": "g22_final_classifier_v1", "state_dict": model.state_dict(),
                        "model_type": "cnn", "model_config": MODEL_CONFIG,
                        "vocabulary": {"<PAD>": 0, "<UNK>": 1, "known": 2},
                        "max_length": 128}, checkpoint)
            restored, vocabulary, metadata = load_final_checkpoint(checkpoint)
            self.assertFalse(restored.training)
            self.assertEqual(vocabulary["known"], 2)
            self.assertEqual(metadata["max_length"], 128)
            with torch.no_grad():
                self.assertTrue(torch.equal(model(tokens), restored(tokens)))


if __name__ == "__main__":
    unittest.main()
