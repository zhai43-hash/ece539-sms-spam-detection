# SMS Spam Detection with Similar Message Retrieval

**ECE 539 · G22 · December 6, 2026**

This local prototype classifies an SMS as ham/spam and independently retrieves similar training messages. The completed implementation includes six trained neural checkpoints, a lexical reference model, a frozen MiniLM reranker, cached retrieval index, actual development/held-out results, a browser/CLI demo, and an executed notebook.

**Team presentation:** [editable three-slide PowerPoint with speaker notes](presentation/ECE539_G22_Team_Presentation.pptx), [PDF](presentation/ECE539_G22_Team_Presentation.pdf), and [the actual synthetic-input trace shown on slide 2](presentation/input_trace.json).

## Run the saved system

Use Python 3.11 from the repository root. Installation downloads packages; the model command downloads about 91 MB of public encoder weights. No API key is needed.

```bash
python -m pip install -r requirements-final.txt
python restore_pilot.py
python -m src.retrieval download-model --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41
python demo.py --serve
```

Open **http://127.0.0.1:8539**. The server binds to localhost, loads the classifier/encoder/index at startup, and does not save or log submitted message text. Stop with Ctrl+C. Alternatively:

```bash
python demo.py --text "Congratulations! You have won a prize. Call now to claim."
python -m src.finalize_system verify
python tests/test_integration.py --artifacts
```

`restore_pilot.py` verifies and restores the immutable November archive, including audited data and the logistic reference. It replaces archived pilot paths but does not touch the new `artifacts/final/`, `models/final/`, or retrieval directories. Final weights/index/results are versioned directly. Encoder downloads are checked by immutable revision and content hashes; a different acquisition timestamp does not invalidate identical assets.

Open [final_notebook.ipynb](final_notebook.ipynb) for actual saved summaries, curves, architecture, held-out metrics and retrieval diagnostics. Its cells do not train or open the held-out CSV. November work remains separately documented in [PILOT.md](PILOT.md), `progress_notebook.ipynb`, and `pilot_artifacts.zip`.

To execute the notebook interactively, optionally install a Jupyter environment with `python -m pip install jupyterlab ipykernel`, then run `python -m jupyter lab`. These notebook-only packages are not required for the CLI or demo.

## Actual held-out findings

All model/threshold choices and the integrated system were frozen before held-out evaluation. The test set contains **773 messages: 677 ham and 96 spam**. The primary comparison uses the same fixed threshold **0.5**.

| Classifier | Test spam F1 at 0.5 | Runs | Trainable parameters |
|---|---:|---:|---:|
| Mean-pool + shared MLP | 0.8939 ± 0.0107 | 3 paired seeds | 201,025 |
| Conv/max-pool + shared MLP | 0.9245 ± 0.0213 | 3 paired seeds | 213,377 |
| TF-IDF + logistic reference | 0.9278 | 1 preserved fit | Separate lexical model |

± is **sample SD across initialization seeds on one fixed split**, not a confidence interval or uncertainty across datasets. CNN exceeded the matched mean-pool model on each test seed; the logistic reference remained competitive. Development F1 at 0.5 was 0.8710 ± 0.0187 for CNN versus 0.8780 ± 0.0173 for mean pooling, so these results do not establish general superiority of CNNs.

The demo uses **CNN seed 539, epoch 10, threshold 0.55**, selected only on development data. Its held-out precision/recall/F1 are **0.9570 / 0.9271 / 0.9418**, with TN=673, FP=4, FN=7, TP=89. The logistic reference at its separately frozen development threshold 0.60 has the same aggregate counts/F1; this does not imply identical per-message decisions. These tuned results are separate from the fixed-0.5 comparison.

Authoritative evidence: [neural development summary](artifacts/final/classification/summary.json), [neural held-out summary](artifacts/final/classification/test_evaluation/summary.json), [logistic reference freeze](artifacts/final/logistic_reference/frozen_reference.json), [logistic held-out metrics](artifacts/final/logistic_reference/test_evaluation/metrics.json), [system freeze](artifacts/final/frozen_system.json), and [neural selection freeze](artifacts/final/classification/frozen_selection.json). Per-run directories contain checkpoints, predictions, configurations and learning curves.

## Data and controls

Dataset: **SMS Spam Collection**, Almeida and Hidalgo (2011), UCI Machine Learning Repository, [DOI 10.24432/C5CC84](https://doi.org/10.24432/C5CC84), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Official source](https://archive.ics.uci.edu/dataset/228/sms+spam+collection). The audited source contains 5,574 valid messages. Lowercasing, whitespace normalization and consistent-label exact deduplication remove 415 redundant rows, leaving **5,159 messages: 4,517 ham and 642 spam (12.44%)**.

| Partition | Ham | Spam | Total |
|---|---:|---:|---:|
| Train | 3,162 | 450 | 3,612 |
| Development/validation | 678 | 96 | 774 |
| Test | 677 | 96 | 773 |

The preserved stratified 70/15/15 split uses seed 539. Exact normalized texts/row hashes do not cross partitions. Vocabulary, TF-IDF vocabulary/IDF and retrieval references use training data only. [Data audit](artifacts/data_audit.json) and [split manifest](artifacts/split_manifest.json) record provenance/checksums. Near-duplicate campaign templates may still cross partitions; exact deduplication is not campaign-level separation.

## Connected stages

```text
SMS → lowercase + whitespace normalization
 ├─ word IDs (128) → trainable embedding (64)
 │    → CNN: Conv1D(64, width 3) + ReLU + masked max pool
 │      OR baseline: masked mean pool
 │    → shared Linear(64,32) + ReLU + Dropout(.2) + Linear(32,1)
 │    → sigmoid → frozen development threshold → ham/spam
 └─ training-fitted TF-IDF → at most 20 positive-cosine training candidates
      → frozen MiniLM query/reference vectors (384) → cosine rerank → top 3
```

Classifiers, including embeddings, train **from scratch**. Paired seeds **539, 540, 541** share exactly identical initial embedding/head tensors, batch-order seeds and training budgets. This compares two encoders (convolution plus max pooling versus mean pooling), not an isolated convolution ablation. CNN adds 12,352 parameters.

Training: regex word tokens; vocabulary cap 5,000 including PAD/UNK, minimum frequency 2 (actual size 3,108); length 128; Adam learning rate 0.001; unweighted BCEWithLogitsLoss; batch 32; maximum 20 epochs; patience 3; restore minimum-development-loss checkpoint. A predeclared 0.05–0.95 threshold grid maximizes development spam F1, then precision, then higher threshold. Demo selection uses development F1, precision, lower BCE, model name and seed. Every frozen candidate is evaluated on test; none is selected using test results.

The reranker is **[sentence-transformers/all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)**, Apache-2.0, revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. Frozen evaluation-mode transformer outputs use attention-mask mean pooling and L2 normalization to produce 384-dimensional vectors, at most 256 WordPieces. All 3,612 training reference vectors are cached. There is no predicted-class filter. No positive lexical match returns explicit `no_match` and skips neural query encoding. Reranking cannot recover references excluded by lexical candidate selection.

The UI distinguishes classifier probability from lexical/semantic similarity, reports unknown tokens and classifier truncation, and rejects empty/nonword input. Similar examples are references, not causal explanations. Classifier probabilities have not been calibrated.

## Retrieval findings and qualitative checks

On held-out queries, both methods return three references for **772/773 (99.87%)** queries. Among covered queries, mean same-label fraction changes from **96.89% (TF-IDF top 3) to 97.71% (MiniLM top 3)**. This is a **label-agreement diagnostic, not semantic relevance accuracy**. Ham agreement decreases slightly (98.67% → 98.42%); spam increases (84.38% → 92.71%). Coverage is identical because reranking cannot add candidates.

The fixed 20-query development diagnostic uses stable row hashes and four archived-pilot outcome strata, selected before retrieval comparison. Both methods have 78.33% label agreement on this intentionally error-enriched subset. [Per-query outputs](artifacts/retrieval_eval/fixed_dev20_results.json) and [AI-assisted qualitative review](artifacts/retrieval_eval/fixed_dev20_qualitative_review.json) preserve IDs and textual evidence. These are not independent human relevance annotations. A failure case is benign “nokia phone is lovly..”: product similarity can retrieve misleading lottery/auction spam.

[Development diagnostics](artifacts/retrieval_eval/metrics.json) and [held-out diagnostics](artifacts/final/retrieval_test/metrics.json) include class-specific results and timing. On 20 warm held-out queries, local CPU retrieval median was **8.71 ms**, p95 **12.59 ms**, excluding model/index loading and warmup. [Actual demo traces](artifacts/final/demo_traces.json) record one correct spam and one missed spam, tensor shapes, logits and references.

## Reproduce training without replacing saved results

The training/evaluation CLIs protect existing results from implicit overwrite. Use a **new empty destination** for a complete fresh run:

```bash
python reproduce_final.py --destination ../g22-reproduction --run
```

The helper uses the current Python environment, copies code and the immutable archive, restores audited splits, reuses verified encoder assets when present (otherwise downloads the exact revision), and executes training, retrieval development evaluation, freezing, and separate held-out evaluations. Omitting `--run` prepares files and an exact command plan without training. It never installs packages or mutates the source checkout. Qualitative review of a new run remains a separate explicitly attributed interpretation step.

Commands executed in the fresh directory:

```bash
python -m src.train_final train --seeds 539 540 541
python -m src.retrieval build
python -m src.evaluate_retrieval
python -m src.finalize_system freeze
python -m src.train_final evaluate-test --selection artifacts/final/classification/frozen_selection.json
python -m src.finalize_system evaluate-reference
python -m src.evaluate_retrieval --partition test --freeze-manifest artifacts/final/frozen_system.json --output-dir artifacts/final/retrieval_test
```

Additional verification and actual execution traces:

```bash
python -m unittest discover -s tests
python tests/test_integration.py --artifacts
python -m src.finalize_system verify
python -m src.demo_trace
```

Tests cover paired initialization, padding, vocabulary boundaries, test-access guards, cache identity, positive candidates, no-match behavior and reranking consistency. Explicit artifact tests load the real checkpoint/index/MiniLM, check reference identities/no held-out IDs, and exercise empty/short/truncated inputs. Ordinary discovery skips these artifact tests unless `--artifacts` is passed.

## Scope and provenance

This is a course prototype on historical English SMS and one fixed split. There is no modern deployment validation, campaign-disjoint evaluation, probability calibration, or independent retrieval-relevance benchmark. The December system differs from the November pilot's linear CNN head/settings; pilot results are historical records, not the controlled final comparison.

Code implementation, experiment orchestration, documentation, qualitative review and presentation preparation used AI assistance. Metrics come from actual local executions; qualitative judgments are explicitly labeled. Team-member contribution claims have not been invented. The executable code and hashed artifacts document the implementation and evidence.
