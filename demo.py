"""Local SMS classifier + train-only similar-message retrieval demo.

Run ``python demo.py --text 'your message'`` or ``python demo.py --serve``.
The HTTP server binds only to 127.0.0.1 and does not log submitted SMS text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


class SMSDemo:
    def __init__(self, config_path: Path | None = None):
        from src.final_models import load_final_checkpoint
        from src.retrieval import SimilarMessageRetriever

        torch.set_num_threads(2)
        started = time.perf_counter()
        config_path = config_path or ROOT / "artifacts/final/demo_config.json"
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        checkpoint = ROOT / self.config["checkpoint"]
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != self.config["checkpoint_sha256"]:
            raise RuntimeError("Demo checkpoint does not match its frozen configuration.")
        self.model, self.vocab, self.metadata = load_final_checkpoint(checkpoint)
        self.model.eval()
        self.threshold = float(self.config["threshold"])
        self.retriever = SimilarMessageRetriever.load(index_dir=ROOT / self.config["retrieval_index"], device="cpu")
        self.retriever.warmup()
        self.load_seconds = time.perf_counter() - started
        self._lock = threading.Lock()

    def analyze(self, text: str) -> dict:
        from src.final_models import encode_texts

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Enter a non-empty SMS message.")
        if len(text) > 10000:
            raise ValueError("Please limit input to 10,000 characters.")
        normalized = " ".join(text.lower().split())
        tokens = re.findall(r"\b\w+\b", normalized)
        if not tokens:
            raise ValueError("Enter at least one word or number.")
        started = time.perf_counter()
        with self._lock:
            encoded = encode_texts([normalized], self.vocab, max_length=128)
            # The public encoder may return a tensor or an array; inference uses CPU longs.
            input_ids = torch.as_tensor(encoded, dtype=torch.long)
            with torch.inference_mode():
                logit = float(self.model(input_ids).reshape(-1)[0])
                probability = float(torch.sigmoid(torch.tensor(logit)))
            classification_seconds = time.perf_counter() - started
            retrieval = self.retriever.retrieve(normalized, top_k=3)
        return {
            "input": text,
            "normalized_input": normalized,
            "classification": {
                "label": "spam" if probability >= self.threshold else "ham",
                "spam_probability": probability,
                "threshold": self.threshold,
                "logit": logit,
                "model": self.config["model"],
                "seed": self.config["seed"],
                "token_count": len(tokens),
                "used_token_count": min(len(tokens), 128),
                "truncated": len(tokens) > 128,
                "unknown_token_count": sum(token not in self.vocab for token in tokens[:128]),
            },
            "retrieval": retrieval,
            "timing_seconds": {
                "classification": classification_seconds,
                "total_warm_request": time.perf_counter() - started,
                "model_and_index_load": self.load_seconds,
            },
            "note": "Spam probability is a classifier score, not a calibrated guarantee. Similarity scores rank training examples; they are not probabilities or causal explanations.",
        }


def serve(demo: SMSDemo, port: int) -> None:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, status: int, body: bytes, content_type: str) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/":
                self._reply(200, (ROOT / "web/index.html").read_bytes(), "text/html; charset=utf-8")
            else:
                self._reply(404, b"Not found", "text/plain")

        def do_POST(self):
            if self.path != "/api/analyze":
                self._reply(404, b"Not found", "text/plain")
                return
            try:
                size = int(self.headers.get("Content-Length", "0"))
                if not 0 < size <= 100000:
                    raise ValueError("Invalid request size.")
                data = json.loads(self.rfile.read(size))
                result = demo.analyze(data.get("text"))
                self._reply(200, json.dumps(result, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")
            except (ValueError, TypeError, AttributeError) as exc:
                self._reply(400, json.dumps({"error": str(exc)}).encode(), "application/json")

        def log_message(self, format, *args):
            pass

    print(f"G22 local demo: http://127.0.0.1:{port} (Ctrl+C to stop)", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--text")
    mode.add_argument("--serve", action="store_true")
    parser.add_argument("--port", type=int, default=8539)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    try:
        demo = SMSDemo(args.config)
        if args.serve:
            serve(demo, args.port)
        else:
            print(json.dumps(demo.analyze(args.text), indent=2, ensure_ascii=False))
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Demo unavailable: {exc}\nSee README.md for artifact restoration and model setup.\n")


if __name__ == "__main__":
    main()
