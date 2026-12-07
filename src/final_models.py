"""Matched mean-pooling and convolutional SMS classifiers for the final study.

The two encoders share an embedding width and the SAME 64->32->1 head.
Convolution plus max pooling versus mean pooling is an encoder comparison, not
an isolated convolution ablation. The preliminary pilot is intentionally separate.
"""
from __future__ import annotations

import hashlib
import re
from collections import Counter
from pathlib import Path

import torch
from torch import nn


TOKEN_PATTERN = r"\b\w+\b"
MODEL_CONFIG = {
    "embedding_dim": 64,
    "hidden_dim": 32,
    "conv_channels": 64,
    "kernel_size": 3,
    "dropout": 0.2,
    "head": "Linear(64,32), ReLU, Dropout(0.2), Linear(32,1)",
}


def tokenize(text: str) -> list[str]:
    """Apply the same normalization to corpus rows and interactive demo input."""
    return re.findall(TOKEN_PATTERN, " ".join(text.lower().split()))


def build_vocab(texts: list[str], max_vocab: int = 5000, min_frequency: int = 2) -> dict[str, int]:
    if max_vocab < 2 or min_frequency < 1:
        raise ValueError("Vocabulary requires two special IDs and a positive minimum frequency.")
    counts = Counter(token for text in texts for token in tokenize(text))
    vocab = {"<PAD>": 0, "<UNK>": 1}
    for token in sorted(counts, key=lambda item: (-counts[item], item)):
        if counts[token] >= min_frequency and len(vocab) < max_vocab:
            vocab[token] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_length: int = 128) -> torch.Tensor:
    if max_length < 1:
        raise ValueError("max_length must be positive.")
    encoded = torch.zeros((len(texts), max_length), dtype=torch.long)
    for i, text in enumerate(texts):
        ids = [vocab.get(token, 1) for token in tokenize(text)[:max_length]]
        if ids:
            encoded[i, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    return encoded


def encoding_statistics(texts: list[str], encoded: torch.Tensor, max_length: int = 128) -> dict:
    retained = int(encoded.ne(0).sum())
    unknown = int(encoded.eq(1).sum())
    return {
        "rows": len(texts),
        "empty_after_tokenization": int(encoded.ne(0).sum(dim=1).eq(0).sum()),
        "rows_truncated": sum(len(tokenize(text)) > max_length for text in texts),
        "retained_tokens": retained,
        "unknown_tokens": unknown,
        "unknown_fraction": unknown / max(1, retained),
    }


def masked_mean_pool(embeddings: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """[batch,length,features] -> [batch,features], excluding padding from divisor."""
    mask = valid.unsqueeze(-1).to(embeddings.dtype)
    return (embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)


def masked_max_pool(features: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Pool [batch,features,length] only at non-padding token centers."""
    maximum = features.masked_fill(~valid.unsqueeze(1), float("-inf")).amax(dim=2)
    return torch.where(valid.any(dim=1, keepdim=True), maximum, torch.zeros_like(maximum))


class SMSClassifier(nn.Module):
    def __init__(self, vocab_size: int, model_type: str, config: dict | None = None):
        super().__init__()
        cfg = {**MODEL_CONFIG, **(config or {})}
        if model_type not in {"mean", "cnn"}:
            raise ValueError("model_type must be 'mean' or 'cnn'.")
        if cfg["conv_channels"] != cfg["embedding_dim"] or cfg["kernel_size"] % 2 != 1:
            raise ValueError("Matched heads require equal encoder widths and an odd convolution kernel.")
        self.model_type = model_type
        self.config = cfg
        self.embedding = nn.Embedding(vocab_size, cfg["embedding_dim"], padding_idx=0)
        self.conv = (nn.Conv1d(cfg["embedding_dim"], cfg["conv_channels"],
                               cfg["kernel_size"], padding=cfg["kernel_size"] // 2)
                     if model_type == "cnn" else None)
        self.head = nn.Sequential(
            nn.Linear(cfg["embedding_dim"], cfg["hidden_dim"]), nn.ReLU(),
            nn.Dropout(cfg["dropout"]), nn.Linear(cfg["hidden_dim"], 1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        valid = tokens.ne(0)
        embeddings = self.embedding(tokens)
        if self.conv is None:
            pooled = masked_mean_pool(embeddings, valid)
        else:
            pooled = masked_max_pool(self.conv(embeddings.transpose(1, 2)).relu(), valid)
        return self.head(pooled).squeeze(-1)


def tensor_state_hash(module: nn.Module) -> str:
    """Hash tensor names, dtypes, dimensions, and bytes (not archive timestamps)."""
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        tensor = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(tensor.dtype).encode())
        digest.update(str(tuple(tensor.shape)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def make_paired_models(vocab_size: int, seed: int, config: dict | None = None) -> tuple[dict, dict]:
    """Exactly share initial embedding/head tensors; CNN has extra random weights."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        mean = SMSClassifier(vocab_size, "mean", config)
        # Separate generator stream for the CNN-specific convolution.
        torch.manual_seed(seed + 1_000_000)
        cnn = SMSClassifier(vocab_size, "cnn", config)
        cnn.embedding.load_state_dict(mean.embedding.state_dict())
        cnn.head.load_state_dict(mean.head.state_dict())
    hashes = {
        "seed": seed,
        "embedding_sha256": tensor_state_hash(mean.embedding),
        "head_sha256": tensor_state_hash(mean.head),
        "cnn_convolution_sha256": tensor_state_hash(cnn.conv),
        "paired_embedding_identical": tensor_state_hash(mean.embedding) == tensor_state_hash(cnn.embedding),
        "paired_head_identical": tensor_state_hash(mean.head) == tensor_state_hash(cnn.head),
    }
    if not (hashes["paired_embedding_identical"] and hashes["paired_head_identical"]):
        raise RuntimeError("Initial paired weights differ.")
    return {"mean": mean, "cnn": cnn}, hashes


def load_final_checkpoint(path: str | Path) -> tuple[SMSClassifier, dict[str, int], dict]:
    """Load a portable inference checkpoint; returns (eval model, vocab, metadata)."""
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "g22_final_classifier_v1":
        raise ValueError("Not a final-study inference checkpoint.")
    vocab = checkpoint["vocabulary"]
    if vocab.get("<PAD>") != 0 or vocab.get("<UNK>") != 1:
        raise ValueError("Checkpoint has incompatible special tokens.")
    model = SMSClassifier(len(vocab), checkpoint["model_type"], checkpoint["model_config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    metadata = {key: value for key, value in checkpoint.items() if key not in {"state_dict", "vocabulary"}}
    return model, vocab, metadata
