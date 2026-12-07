"""Contract tests for candidate filtering, reranking, diagnostics and test access."""
from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.retrieval import SimilarMessageRetriever, make_vectorizer, EMBEDDING_DIM, encoder_content_sha256
from src.evaluate_retrieval import diagnostic_metrics, load_evaluation_rows


class FakeEncoder:
    def __init__(self):
        self.calls = []

    def encode(self, texts, batch_size=32):
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
        vectors[:, 1] = 1
        return vectors


def fixture(texts, labels=None):
    labels = labels or ["ham" if i % 2 else "spam" for i in range(len(texts))]
    refs = [{"row_id": f"{i:064x}", "text": text, "label": labels[i]} for i, text in enumerate(texts)]
    vectorizer = make_vectorizer()
    matrix = vectorizer.fit_transform(texts)
    vectors = np.zeros((len(texts), EMBEDDING_DIM), dtype=np.float32)
    angles = np.linspace(0.1, 1.4, len(texts))
    vectors[:, 0], vectors[:, 1] = np.cos(angles), np.sin(angles)
    encoder = FakeEncoder()
    factory_calls = []
    def factory():
        factory_calls.append(True)
        return encoder
    return SimilarMessageRetriever(refs, vectorizer, matrix, vectors, factory,
                                   {"reference_partition": "train"}), encoder, factory_calls


class RetrievalContractTests(unittest.TestCase):
    def test_positive_candidates_are_capped_at_twenty(self):
        retriever, _, _ = fixture([f"common token{i:02}" for i in range(25)] + ["unrelated lunch"])
        _, indices, scores = retriever.lexical_candidates("common")
        self.assertEqual(len(indices), 20)
        self.assertTrue(all(scores[i] > 0 for i in indices))
        self.assertNotIn(25, indices)
        self.assertEqual(indices, list(range(20)))  # stable row-ID tie break

    def test_rerank_never_introduces_an_outside_candidate(self):
        retriever, _, _ = fixture([f"common token{i:02}" for i in range(25)])
        result = retriever.retrieve("common")
        self.assertEqual([r["row_id"] for r in result["reranked_top3"]], [f"{i:064x}" for i in (19, 18, 17)])
        self.assertEqual(result["candidate_count"], 20)
        self.assertTrue(all("lexical_score" in r and "semantic_score" in r for r in result["reranked_top3"]))

    def test_no_positive_match_skips_encoder_entirely(self):
        retriever, encoder, factory_calls = fixture(["free award", "hello friend"])
        for text in ("qzxvzzq", "", "  !!!  "):
            result = retriever.retrieve(text)
            self.assertEqual(result["status"], "no_match")
            self.assertEqual(result["candidate_count"], 0)
            self.assertEqual(result["lexical_top3"], [])
            self.assertEqual(result["reranked_top3"], [])
        self.assertEqual(factory_calls, [])
        self.assertEqual(encoder.calls, [])

    def test_both_labels_are_retained_and_fewer_than_three_is_allowed(self):
        retriever, _, _ = fixture(["award free", "award hello", "lunch dinner"], ["spam", "ham", "ham"])
        result = retriever.retrieve("AWARD \t  ")
        self.assertEqual(result["normalized_query"], "award")
        self.assertEqual(result["candidate_count"], 2)
        self.assertEqual({r["label"] for r in result["reranked_top3"]}, {"ham", "spam"})
        self.assertEqual(len(result["reranked_top3"]), 2)

    def test_rerank_ties_are_deterministic(self):
        retriever, _, _ = fixture(["common alpha", "common bravo", "common delta"])
        retriever.embeddings[:] = retriever.embeddings[0]
        result = retriever.retrieve("common")
        self.assertEqual([r["row_id"] for r in result["reranked_top3"]], [f"{i:064x}" for i in range(3)])

    def test_batch_matches_single_queries_and_skips_oov_query_encoding(self):
        retriever, encoder, _ = fixture(["award free", "award hello", "lunch dinner"])
        batch = retriever.retrieve_many(["award", "qzxvzzq", "lunch"])
        self.assertEqual(encoder.calls, [["award", "lunch"]])
        single = [retriever.retrieve(text) for text in ("award", "qzxvzzq", "lunch")]
        for a, b in zip(batch, single):
            self.assertEqual(a["status"], b["status"])
            self.assertEqual(a["reranked_top3"], b["reranked_top3"])

    def test_label_agreement_is_conditional_on_coverage(self):
        records = [{"true_label": "ham", "refs": [{"label": "ham"}, {"label": "spam"}]},
                   {"true_label": "spam", "refs": []}]
        metrics = diagnostic_metrics(records, "refs")
        self.assertEqual(metrics["coverage"], 0.5)
        self.assertEqual(metrics["mean_label_agreement_given_coverage"], 0.5)
        self.assertEqual(metrics["three_reference_coverage"], 0.0)
        self.assertIsNone(metrics["by_true_class"]["spam"]["mean_label_agreement_given_coverage"])

    def test_test_partition_rejected_without_freeze_before_csv_access(self):
        with patch("src.evaluate_retrieval.csv.DictReader", side_effect=AssertionError("CSV accessed")):
            with self.assertRaisesRegex(ValueError, "freeze-manifest"):
                load_evaluation_rows("test", Path("nonexistent-index"), None)

    def test_encoder_identity_survives_redownload_but_rejects_changed_weights(self):
        manifest = {"model_id": "example", "revision": "a" * 40, "embedding_dimension": 384,
                    "max_length_wordpieces": 256, "pooling": "mean + L2", "frozen": True,
                    "files_sha256": {"weights": "b" * 64}, "downloaded_at_utc": "first download"}
        redownloaded = {**manifest, "downloaded_at_utc": "later download"}
        self.assertEqual(encoder_content_sha256(manifest), encoder_content_sha256(redownloaded))
        changed = {**redownloaded, "files_sha256": {"weights": "c" * 64}}
        self.assertNotEqual(encoder_content_sha256(manifest), encoder_content_sha256(changed))


if __name__ == "__main__":
    unittest.main()
