"""Contract and optional saved-artifact integration checks, with no new training.

Run from the repository root:
    python tests/test_integration.py
    python tests/test_integration.py --artifacts

The default suite uses small synthetic references and a recording encoder to
check branch behavior without downloading MiniLM. The explicit --artifacts run
also loads the final checkpoint, audited training index, and local frozen
MiniLM. Missing final artifacts fail that requested run. Tests never load test
message text or compute held-out performance. Split IDs are bookkeeping only.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from demo import SMSDemo
from src.data_interface import load_partition
from src.final_models import encode_texts
from src.retrieval import EMBEDDING_DIM, SimilarMessageRetriever, make_vectorizer

RUN_ARTIFACTS = "--artifacts" in sys.argv
if RUN_ARTIFACTS:
    sys.argv.remove("--artifacts")


class RecordingEncoder:
    """Deterministic stand-in records exactly which texts need neural encoding."""

    def __init__(self):
        self.calls = []

    def encode(self, texts, batch_size=32):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        vectors[:, 0] = 1
        return vectors


def synthetic_retriever():
    references = []
    for index in range(25):
        text = f"shared offer reference{index}"
        references.append({"row_id": hashlib.sha256(text.encode()).hexdigest(),
                           "text": text, "label": "spam" if index % 2 else "ham"})
    references.sort(key=lambda row: row["row_id"])
    vectorizer = make_vectorizer()
    matrix = vectorizer.fit_transform([row["text"] for row in references]).tocsr()
    embeddings = np.zeros((len(references), EMBEDDING_DIM), dtype=np.float32)
    for index in range(len(references)):
        angle = index / 30
        embeddings[index, 0] = np.cos(angle)
        embeddings[index, 1] = np.sin(angle)
    encoder = RecordingEncoder()
    factory = mock.Mock(return_value=encoder)
    retriever = SimilarMessageRetriever(references, vectorizer, matrix, embeddings,
                                       factory, {"reference_partition": "train"})
    return retriever, encoder, factory


class FixedLogit(torch.nn.Module):
    def forward(self, input_ids):
        return torch.zeros(input_ids.shape[0], dtype=torch.float32)


def synthetic_demo():
    # Exercise production analyze(), while isolating unavailable saved models.
    instance = SMSDemo.__new__(SMSDemo)
    instance.model = FixedLogit().eval()
    instance.vocab = {"<PAD>": 0, "<UNK>": 1, "shared": 2, "offer": 3}
    instance.config = {"model": "synthetic-contract-only", "seed": 539}
    instance.threshold = 0.5
    instance.retriever, _, _ = synthetic_retriever()
    instance.load_seconds = 0.0
    instance._lock = threading.Lock()
    return instance


def assert_reference_contract(case, retriever, query, result):
    _, indices, scores = retriever.lexical_candidates(query)
    case.assertLessEqual(len(indices), 20)
    case.assertEqual(result["candidate_count"], len(indices))
    candidate_ids = {retriever.references[index]["row_id"] for index in indices}
    by_id = {row["row_id"]: row for row in retriever.references}
    case.assertTrue(all(float(scores[index]) > 0 for index in indices))
    for key in ("lexical_top3", "reranked_top3"):
        returned = result[key]
        case.assertLessEqual(len(returned), 3)
        case.assertEqual(len({row["row_id"] for row in returned}), len(returned))
        for row in returned:
            case.assertIn(row["row_id"], candidate_ids)
            source = by_id[row["row_id"]]
            case.assertEqual(row["text"], source["text"])
            case.assertEqual(row["label"], source["label"])
            case.assertTrue(math.isfinite(row["lexical_score"]))
            case.assertGreater(row["lexical_score"], 0)
            case.assertLessEqual(row["lexical_score"], 1 + 1e-5)
            if key == "reranked_top3":
                case.assertTrue(math.isfinite(row["semantic_score"]))
                case.assertGreaterEqual(row["semantic_score"], -1 - 1e-5)
                case.assertLessEqual(row["semantic_score"], 1 + 1e-5)
    if indices:
        case.assertEqual(len(result["lexical_top3"]), min(3, len(indices)))
        case.assertEqual(len(result["reranked_top3"]), min(3, len(indices)))


class InterfaceContractTests(unittest.TestCase):
    def test_empty_and_nonword_input_rejected_before_inference(self):
        demo = synthetic_demo()
        with mock.patch.object(demo.model, "forward", side_effect=AssertionError("Inference should not run")):
            for text in (None, 12, "", " \t\n", "!!!", "? ?", "x" * 10001):
                with self.subTest(text=repr(text)[:35]), self.assertRaises(ValueError):
                    demo.analyze(text)

    def test_no_lexical_match_never_loads_or_encodes_neural_query(self):
        retriever, encoder, factory = synthetic_retriever()
        query = "qzxvplkmnqzxvplkmn"
        cold = retriever.retrieve(query)
        self.assertEqual(cold["status"], "no_match")
        self.assertEqual(cold["candidate_count"], 0)
        self.assertEqual(cold["lexical_top3"], [])
        self.assertEqual(cold["reranked_top3"], [])
        factory.assert_not_called()
        self.assertEqual(encoder.calls, [])
        retriever.encoder = encoder
        warm = retriever.retrieve(query)
        self.assertEqual(warm["status"], "no_match")
        self.assertEqual(encoder.calls, [])

    def test_candidate_limits_and_reference_identity(self):
        retriever, encoder, factory = synthetic_retriever()
        result = retriever.retrieve("SHARED offer")
        self.assertEqual(result["candidate_count"], 20)
        assert_reference_contract(self, retriever, "SHARED offer", result)
        self.assertEqual(encoder.calls, [["shared offer"]])
        factory.assert_called_once()
        _, indices, _ = retriever.lexical_candidates("shared offer")
        self.assertEqual({retriever.references[i]["label"] for i in indices}, {"ham", "spam"})

    def test_batched_no_match_queries_skip_encoder(self):
        retriever, encoder, _ = synthetic_retriever()
        results = retriever.retrieve_many(["qzxvplkmnqzxvplkmn", "shared offer", "zzzzvxxxxqqqq"])
        self.assertEqual([row["status"] for row in results], ["no_match", "ok", "no_match"])
        self.assertEqual(encoder.calls, [["shared offer"]])

    def test_missing_index_fails_clearly(self):
        with tempfile.TemporaryDirectory(prefix="g22-missing-index-") as directory:
            with self.assertRaises(FileNotFoundError) as caught:
                SimilarMessageRetriever.load(Path(directory))
            self.assertIn("manifest.json", str(caught.exception))

    def test_short_query_scores_are_separate_and_finite(self):
        result = synthetic_demo().analyze("shared")
        classification = result["classification"]
        self.assertEqual(classification["used_token_count"], 1)
        self.assertFalse(classification["truncated"])
        self.assertTrue(math.isfinite(classification["logit"]))
        self.assertGreaterEqual(classification["spam_probability"], 0)
        self.assertLessEqual(classification["spam_probability"], 1)
        self.assertIn("semantic_score", result["retrieval"]["reranked_top3"][0])
        self.assertNotIn("semantic_score", classification)
        self.assertNotIn("spam_probability", result["retrieval"]["reranked_top3"][0])

    def test_truncation_boundary_is_reported_and_encoder_agrees(self):
        demo = synthetic_demo()
        for length in (1, 128, 129):
            text = " ".join(["shared"] * length)
            result = demo.analyze(text)["classification"]
            self.assertEqual(result["token_count"], length)
            self.assertEqual(result["used_token_count"], min(length, 128))
            self.assertEqual(result["truncated"], length > 128)
            encoded = encode_texts([text], demo.vocab, max_length=128)
            self.assertEqual(tuple(encoded.shape), (1, 128))
            self.assertEqual(int(encoded.ne(0).sum()), min(length, 128))


@unittest.skipUnless(RUN_ARTIFACTS, "Use --artifacts to require the real final checkpoint/index/MiniLM")
class SavedArtifactIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.demo = SMSDemo()
        cls.retriever = cls.demo.retriever
        cls.train = load_partition("train")

    def test_index_contains_exact_training_rows_and_no_heldout_ids(self):
        manifest = json.loads((ROOT / "artifacts/split_manifest.json").read_text(encoding="utf-8"))
        by_id = {row["row_id"]: row for row in self.train}
        references = self.retriever.references
        indexed_ids = {row["row_id"] for row in references}
        self.assertEqual(indexed_ids, set(by_id))
        self.assertEqual(len(indexed_ids), len(references))
        for partition in ("validation", "test"):
            self.assertTrue(indexed_ids.isdisjoint(manifest["partitions"][partition]["row_ids"]))
        for row in references:
            self.assertEqual(row["text"], by_id[row["row_id"]]["text"])
            self.assertEqual(row["label"], by_id[row["row_id"]]["label"])

    def test_real_no_match_bypasses_query_encoding(self):
        query = "qzxvplkmnqzxvplkmnqzxvplkmn"
        self.assertEqual(self.retriever.lexical_candidates(query)[1], [])
        with mock.patch.object(self.retriever, "encoder", RecordingEncoder()):
            encoder = self.retriever.encoder
            result = self.retriever.retrieve(query)
            self.assertEqual(result["status"], "no_match")
            self.assertEqual(encoder.calls, [])

    def test_real_checkpoint_and_frozen_encoder_end_to_end(self):
        query = "Congratulations! You have won a free prize. Call now."
        result = self.demo.analyze(query)
        classification = result["classification"]
        for name in ("logit", "spam_probability", "threshold"):
            self.assertTrue(math.isfinite(classification[name]))
        self.assertGreaterEqual(classification["spam_probability"], 0)
        self.assertLessEqual(classification["spam_probability"], 1)
        self.assertEqual(classification["label"], "spam" if classification["spam_probability"] >= classification["threshold"] else "ham")
        self.assertEqual(result["retrieval"]["status"], "ok")
        assert_reference_contract(self, self.retriever, query, result["retrieval"])
        encoder = self.retriever.encoder
        self.assertFalse(encoder.model.training)
        self.assertTrue(all(not parameter.requires_grad for parameter in encoder.model.parameters()))
        self.assertEqual(encoder.model.config.hidden_size, 384)

    def test_real_empty_short_and_truncated_input(self):
        with self.assertRaises(ValueError):
            self.demo.analyze("  ")
        short = self.demo.analyze("hello")
        self.assertTrue(math.isfinite(short["classification"]["spam_probability"]))
        long = self.demo.analyze(" ".join(["hello"] * 129))
        self.assertEqual(long["classification"]["token_count"], 129)
        self.assertEqual(long["classification"]["used_token_count"], 128)
        self.assertTrue(long["classification"]["truncated"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
