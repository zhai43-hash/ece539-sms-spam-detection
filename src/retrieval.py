"""Training-only TF-IDF candidates and frozen MiniLM semantic reranking.

Build: python -m src.retrieval build
Query: python -m src.retrieval query --text "Congratulations on your prize"
Download separately: python -m src.retrieval download-model --revision COMMIT_SHA

The neural encoder is loaded lazily. A query without positive lexical matches
returns an explicit no-match result without loading or invoking the encoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import joblib
import numpy as np
import scipy
from scipy import sparse
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer

try:
    from .data_interface import load_partition
    from .prepare_data import normalize
except ImportError:  # also support python src/retrieval.py
    from data_interface import load_partition
    from prepare_data import normalize

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_ENCODER_DIR = ROOT / "models" / "retrieval_encoder"
DEFAULT_INDEX_DIR = ROOT / "artifacts" / "retrieval"
CANDIDATE_LIMIT = 20
TOP_K = 3
EMBEDDING_DIM = 384
MAX_WORDPIECES = 256
MODEL_FILES = ["config.json", "model.safetensors", "tokenizer.json",
               "tokenizer_config.json", "special_tokens_map.json", "vocab.txt",
               "sentence_bert_config.json", "modules.json", "1_Pooling/config.json", "README.md"]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def encoder_content_sha256(manifest: dict) -> str:
    """Portable model identity: acquisition time does not change the encoder."""
    identity = {key: manifest[key] for key in ("model_id", "revision", "embedding_dimension",
                "max_length_wordpieces", "pooling", "frozen", "files_sha256")}
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def verify_encoder(directory: Path) -> dict:
    directory = Path(directory)
    manifest = json.loads((directory / "encoder_manifest.json").read_text(encoding="utf-8"))
    if manifest["model_id"] != MODEL_ID or not re.fullmatch(r"[a-f0-9]{40}", manifest["revision"]):
        raise ValueError("Encoder must be the revision-pinned all-MiniLM-L6-v2 model.")
    if manifest["embedding_dimension"] != EMBEDDING_DIM or not manifest["frozen"]:
        raise ValueError("Encoder provenance does not match the frozen 384-D protocol.")
    for filename, expected in manifest["files_sha256"].items():
        path = directory / filename
        if not path.is_file() or sha256_file(path) != expected:
            raise ValueError(f"Encoder file checksum mismatch: {filename}")
    for required in ("config.json", "model.safetensors", "tokenizer.json"):
        if required not in manifest["files_sha256"]:
            raise ValueError(f"Required encoder artifact missing from manifest: {required}")
    return manifest


def download_encoder(directory: Path = DEFAULT_ENCODER_DIR, revision: str = "main") -> dict:
    """Download only public, non-executable model assets; never use auth tokens."""
    from huggingface_hub import HfApi, snapshot_download
    directory = Path(directory)
    existing = directory / "encoder_manifest.json"
    if existing.exists():
        manifest = verify_encoder(directory)
        if revision == "main" or revision == manifest["revision"]:
            return manifest
        raise ValueError("Directory already contains another revision; choose a new directory.")
    info = HfApi().model_info(MODEL_ID, revision=revision, token=False)
    if not re.fullmatch(r"[a-f0-9]{40}", info.sha):
        raise RuntimeError("Hugging Face did not resolve an immutable commit SHA.")
    print(f"Downloading {MODEL_ID} at {info.sha}", flush=True)
    snapshot_download(repo_id=MODEL_ID, revision=info.sha, local_dir=directory,
                      allow_patterns=MODEL_FILES, token=False, max_workers=4)
    files = {p.relative_to(directory).as_posix(): sha256_file(p)
             for p in sorted(directory.rglob("*"))
             if p.is_file() and ".cache" not in p.parts and p.name != "encoder_manifest.json"}
    manifest = {
        "schema_version": 1, "model_id": MODEL_ID, "revision": info.sha,
        "source_url": f"https://huggingface.co/{MODEL_ID}", "license": "Apache-2.0",
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_dimension": EMBEDDING_DIM, "max_length_wordpieces": MAX_WORDPIECES,
        "pooling": "attention-mask mean pooling, then L2 normalization", "frozen": True,
        "files_sha256": files,
    }
    write_json(existing, manifest)
    return verify_encoder(directory)


class FrozenMiniLMEncoder:
    """HF implementation of the model card's masked mean pooling + L2 norm."""
    def __init__(self, directory: Path = DEFAULT_ENCODER_DIR, device: str = "cpu"):
        os.environ.setdefault("USE_TF", "0")
        os.environ.setdefault("USE_FLAX", "0")
        import torch
        import transformers
        from transformers import AutoModel, AutoTokenizer
        self.manifest = verify_encoder(Path(directory))
        self.device = torch.device(device)
        if self.device.type == "cpu":
            torch.set_num_threads(2)
        self.tokenizer = AutoTokenizer.from_pretrained(str(directory), local_files_only=True,
                                                       trust_remote_code=False)
        self.model = AutoModel.from_pretrained(str(directory), local_files_only=True,
                                               trust_remote_code=False, use_safetensors=True)
        self.model.to(self.device).eval()
        self.model.requires_grad_(False)
        if self.model.config.hidden_size != EMBEDDING_DIM:
            raise ValueError("Unexpected MiniLM output width.")
        self.environment = {"torch": torch.__version__, "transformers": transformers.__version__}

    def encode(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        if not texts:
            return np.empty((0, EMBEDDING_DIM), dtype=np.float32)
        batches = []
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                encoded = self.tokenizer(texts[start:start + batch_size], padding=True,
                                         truncation=True, max_length=MAX_WORDPIECES,
                                         return_tensors="pt").to(self.device)
                hidden = self.model(**encoded).last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
                vectors = F.normalize(pooled, p=2, dim=1)
                batches.append(vectors.cpu().numpy().astype(np.float32, copy=False))
        result = np.concatenate(batches)
        if not np.isfinite(result).all() or result.shape != (len(texts), EMBEDDING_DIM):
            raise RuntimeError("Invalid encoder output.")
        return result


def make_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(ngram_range=(1, 2), max_features=20000,
                           sublinear_tf=True, norm="l2", lowercase=False,
                           token_pattern=r"(?u)\b\w\w+\b")


def build_index(index_dir: Path = DEFAULT_INDEX_DIR, encoder_dir: Path = DEFAULT_ENCODER_DIR,
                batch_size: int = 32, overwrite: bool = False) -> dict:
    index_dir, encoder_dir = Path(index_dir), Path(encoder_dir)
    if (index_dir / "manifest.json").exists() and not overwrite:
        raise FileExistsError("Index exists. Use --overwrite only to deliberately rebuild it.")
    rows = sorted(load_partition("train"), key=lambda row: row["row_id"])
    references = [{key: row[key] for key in ("row_id", "label", "text")} for row in rows]
    vectorizer = make_vectorizer()
    matrix = vectorizer.fit_transform([row["text"] for row in references]).tocsr()
    encoder = FrozenMiniLMEncoder(encoder_dir)
    started = time.perf_counter()
    embeddings = encoder.encode([row["text"] for row in references], batch_size=batch_size)
    embedding_seconds = time.perf_counter() - started
    index_dir.mkdir(parents=True, exist_ok=True)
    write_json(index_dir / "references.json", references)
    joblib.dump(vectorizer, index_dir / "tfidf.joblib", compress=3)
    sparse.save_npz(index_dir / "lexical_matrix.npz", matrix)
    np.save(index_dir / "embeddings.npy", embeddings, allow_pickle=False)
    manifest = {
        "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "reference_partition": "train", "reference_count": len(references),
        "train_csv_sha256": sha256_file(ROOT / "data" / "processed" / "train.csv"),
        "ordered_row_ids_sha256": hashlib.sha256("\n".join(r["row_id"] for r in references).encode()).hexdigest(),
        "normalization": "lowercase and collapse whitespace",
        "tfidf": {"fit_partition": "train", "ngram_range": [1, 2], "max_features": 20000,
                  "sublinear_tf": True, "norm": "l2", "vocabulary_size": len(vectorizer.vocabulary_)},
        "candidate_rule": "all training labels; strictly positive TF-IDF cosine; top 20",
        "candidate_limit": CANDIDATE_LIMIT, "top_k": TOP_K, "class_filter": False,
        "tie_break": "lexical: score then row_id; rerank: semantic score, lexical score, row_id",
        "no_match_behavior": "return no_match, empty references, skip neural encoder",
        "encoder_directory": os.path.relpath(encoder_dir, index_dir).replace(os.sep, "/"),
        "encoder_manifest_sha256": sha256_file(encoder_dir / "encoder_manifest.json"),
        "encoder_content_sha256": encoder_content_sha256(encoder.manifest),
        "encoder": {k: encoder.manifest[k] for k in ("model_id", "revision", "embedding_dimension",
                     "max_length_wordpieces", "pooling", "frozen", "license")},
        "embedding_cache": {"shape": list(embeddings.shape), "dtype": str(embeddings.dtype),
                            "l2_normalized": True, "build_seconds_excluding_encoder_load": embedding_seconds},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "scikit_learn": sklearn.__version__, **encoder.environment},
        "files_sha256": {name: sha256_file(index_dir / name) for name in
                         ("references.json", "tfidf.joblib", "lexical_matrix.npz", "embeddings.npy")},
    }
    write_json(index_dir / "manifest.json", manifest)
    return manifest


class SimilarMessageRetriever:
    def __init__(self, references: list[dict], vectorizer, lexical_matrix,
                 embeddings: np.ndarray, encoder_factory: Callable, provenance: dict):
        self.references = references
        self.vectorizer = vectorizer
        self.lexical_matrix = lexical_matrix
        self.embeddings = embeddings
        self.encoder_factory = encoder_factory
        self.encoder = None
        self.provenance = provenance

    @classmethod
    def load(cls, index_dir: Path = DEFAULT_INDEX_DIR, device: str = "cpu"):
        directory = Path(index_dir)
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        if (manifest["reference_partition"] != "train" or manifest["class_filter"]
                or manifest["candidate_limit"] != CANDIDATE_LIMIT or manifest["top_k"] != TOP_K):
            raise ValueError("Index does not implement the frozen retrieval protocol.")
        for name, expected in manifest["files_sha256"].items():
            if sha256_file(directory / name) != expected:
                raise ValueError(f"Retrieval artifact checksum mismatch: {name}")
        references = json.loads((directory / "references.json").read_text(encoding="utf-8"))
        expected_ids = [r["row_id"] for r in sorted(load_partition("train"), key=lambda r: r["row_id"])]
        if [r["row_id"] for r in references] != expected_ids:
            raise ValueError("Index rows differ from the audited training partition.")
        if sha256_file(ROOT / "data" / "processed" / "train.csv") != manifest["train_csv_sha256"]:
            raise ValueError("Index was built from a different training split.")
        embeddings = np.load(directory / "embeddings.npy", allow_pickle=False)
        if embeddings.shape != (len(references), EMBEDDING_DIM):
            raise ValueError("Embedding cache dimensions differ from reference rows.")
        if not np.isfinite(embeddings).all() or not np.allclose(np.linalg.norm(embeddings, axis=1), 1, atol=1e-5):
            raise ValueError("Embedding cache must contain finite unit vectors.")
        encoder_dir = (directory / manifest["encoder_directory"]).resolve()
        def encoder_factory():
            # A fresh download has a new acquisition timestamp. Bind to model
            # revision/content instead, while still verifying every asset hash.
            encoder_manifest = verify_encoder(encoder_dir)
            if encoder_content_sha256(encoder_manifest) != manifest["encoder_content_sha256"]:
                raise ValueError("Encoder contents changed after index build.")
            return FrozenMiniLMEncoder(encoder_dir, device=device)
        vectorizer = joblib.load(directory / "tfidf.joblib")
        matrix = sparse.load_npz(directory / "lexical_matrix.npz").tocsr()
        if matrix.shape != (len(references), len(vectorizer.vocabulary_)):
            raise ValueError("TF-IDF matrix dimensions differ from index metadata.")
        provenance = {"index_manifest_sha256": sha256_file(directory / "manifest.json"),
                      "reference_partition": "train", "encoder_model": manifest["encoder"]["model_id"],
                      "encoder_revision": manifest["encoder"]["revision"]}
        return cls(references, vectorizer, matrix, embeddings, encoder_factory, provenance)

    def warmup(self) -> float:
        """Return encoder-loading time; do not include this in warm query latency."""
        started = time.perf_counter()
        if self.encoder is None:
            self.encoder = self.encoder_factory()
        return time.perf_counter() - started

    def lexical_candidates(self, text: str) -> tuple[str, list[int], np.ndarray]:
        normalized = normalize(text)
        vector = self.vectorizer.transform([normalized])
        scores = (vector @ self.lexical_matrix.T).toarray().ravel()
        eligible = np.flatnonzero(scores > 0).tolist()
        indices = sorted(eligible, key=lambda i: (-float(scores[i]), self.references[i]["row_id"]))[:CANDIDATE_LIMIT]
        return normalized, indices, scores

    def _result(self, normalized: str, indices: list[int], scores: np.ndarray,
                query_embedding: np.ndarray | None, top_k: int) -> dict:
        def reference(i):
            return {**self.references[i], "lexical_score": float(scores[i])}
        result = {"status": "ok" if indices else "no_match", "normalized_query": normalized,
                  "candidate_count": len(indices), "lexical_top3": [reference(i) for i in indices[:top_k]],
                  "reranked_top3": [], "provenance": self.provenance}
        if not indices:
            result["reason"] = "No training message has positive TF-IDF cosine similarity. Neural reranking skipped."
            return result
        semantic = self.embeddings[indices] @ query_embedding
        order = sorted(range(len(indices)), key=lambda j: (-float(semantic[j]), -float(scores[indices[j]]),
                                                            self.references[indices[j]]["row_id"]))
        result["reranked_top3"] = [{**reference(indices[j]), "semantic_score": float(semantic[j])}
                                   for j in order[:top_k]]
        return result

    def retrieve(self, text: str, top_k: int = TOP_K) -> dict:
        if not isinstance(text, str):
            raise TypeError("Query must be a string.")
        if not 1 <= top_k <= TOP_K:
            raise ValueError("top_k must be between 1 and 3.")
        started = time.perf_counter()
        normalized, indices, scores = self.lexical_candidates(text)
        embedding = None
        loading_seconds = 0.0
        if indices:
            if self.encoder is None:
                loading_seconds = self.warmup()
            embedding = self.encoder.encode([normalized])[0]
        result = self._result(normalized, indices, scores, embedding, top_k)
        result["latency"] = {"total_seconds": time.perf_counter() - started,
                             "encoder_load_seconds": loading_seconds,
                             "scope": "lexical lookup + query encoding + rerank; index load excluded"}
        return result

    def retrieve_many(self, texts: list[str], top_k: int = TOP_K, batch_size: int = 32) -> list[dict]:
        if not 1 <= top_k <= TOP_K:
            raise ValueError("top_k must be between 1 and 3.")
        candidates = [self.lexical_candidates(text) for text in texts]
        active = [i for i, (_, indices, _) in enumerate(candidates) if indices]
        vectors = {}
        if active:
            self.warmup()
            encoded = self.encoder.encode([candidates[i][0] for i in active], batch_size=batch_size)
            vectors = dict(zip(active, encoded))
        return [self._result(normalized, indices, scores, vectors.get(i), top_k)
                for i, (normalized, indices, scores) in enumerate(candidates)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    download = sub.add_parser("download-model")
    download.add_argument("--encoder-dir", type=Path, default=DEFAULT_ENCODER_DIR)
    download.add_argument("--revision", default="main")
    build = sub.add_parser("build")
    build.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    build.add_argument("--encoder-dir", type=Path, default=DEFAULT_ENCODER_DIR)
    build.add_argument("--batch-size", type=int, default=32)
    build.add_argument("--overwrite", action="store_true")
    query = sub.add_parser("query")
    query.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    query.add_argument("--text", required=True)
    args = parser.parse_args()
    if args.command == "download-model":
        result = download_encoder(args.encoder_dir, args.revision)
    elif args.command == "build":
        result = build_index(args.index_dir, args.encoder_dir, args.batch_size, args.overwrite)
    else:
        result = SimilarMessageRetriever.load(args.index_dir).retrieve(args.text)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
