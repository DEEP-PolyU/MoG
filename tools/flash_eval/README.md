# Offline scoring for the Flash experiments

This package reads archived responses and retrieval traces. It makes no provider requests and has no project runtime dependencies. The `mog-flash-eval-v1` tag versions evaluation only. Its parent `mog-final-evidence-v3` identifies the retrieval implementation.

## Score a run

Run from the repository root with Python 3.10 or newer.

```bash
python3 -B -m tools.flash_eval.score --run RUN_DIRECTORY --out NEW_DIRECTORY
python3 -B -m unittest discover -s tests -p test_flash_eval.py
```

The input layout follows the paired three-dataset Flash run. It contains `sample.json`, `run.json`, `report/support_ids.json`, the per-dataset ordinary and IRCoT-5 result JSONL files, and `cases/QUESTION_ID/{plain,ircot5}.json`. The generator and judge in these exports must be `deepseek-v4.1-flash-1017`. The adapter checks their identity, input sample hash, source revision, expected question IDs, saved judgments, final passage IDs and token counts. The output directory must be new. Its manifest records hashes of the inputs, scorer and outputs.

For the fixed v2 to v3 selection replay, append `--replay observed_comparison.csv --replay-git COMMIT` using a full revision. The adapter checks ID alignment, recomputes coverage, and keeps the replay separate from generated answers. Use the original run's ordered passage lists for `v2_ids` and the replay's for `v3_ids`. The caller supplies the replay revision. Keep the originating replay manifest for provenance.

- `qa.csv` reports full-answer scores and token usage for the recorded run. Accuracy uses the saved binary judgment. Match, EM and multiset F1 use the complete normalized output and the best reference. The normalization follows the paper's archived scoring checks.
- `evidence.csv` counts each annotated passage once across its ID aliases. Hit means at least one support, full coverage means every support, and cutoff loss means a complete pool followed by incomplete final coverage. Micro recall weights support groups equally. Macro recall weights questions equally. These exports have no complete chunk relevance labels, so Noise Rate stays empty. The scorer accepts explicit complete relevance annotations via `evidence_metrics`.
- `budgets.csv` reports means, maxima and violations at the 45% limit across individual steps. The IRCoT mode includes its initial retrieval steps. Do not add the two mode counts to measure unique execution work.
- `per_question.csv` preserves values for subsequent auditing. Answer and evidence indicators here use fractions. The summary columns ending in `_pct` are percentages. A failed answer with complete evidence is QAE. Without a separate graph accessibility trace other failures remain unresolved.
- `paired_ircot.csv` compares IRCoT-5 against ordinary answers on paired questions. It does not compare retrieval methods.

## Compare two methods or ablations

```bash
python3 -B -m tools.flash_eval.compare --candidate A.jsonl --reference B.jsonl --support support_ids.json --out new_comparison.json
```

Each file must contain one dataset and mode, one row per question, and model and judge fields. The reported difference is candidate minus reference. The script matches question IDs, text and reference answers, and rejects duplicates. It resamples paired question differences 10,000 times with Python's random.Random(2990) and computes linearly interpolated percentile endpoints in percentage points. Report paired counts alongside any interval. Supplying support groups also reports newly gained, lost and net support per question. For the second activation study use the two-round file as candidate and one-round file as reference.

Before interpreting a comparison, verify the two run manifests for the intended model, graph, prompts, decomposition and augmentation flags, retrieval limits, sample and treatment. Changing more than the declared treatment can confound a comparison. The per-file adapter cannot infer these conditions from predictions alone.

Input accounting includes all prompt tokens on each logical online request, including cache hits and repeated contexts. Report completion and judge tokens separately. Shared requests can lower billed use across modes. Logical counts are for standalone comparisons. Graph construction, provider billing and wall-clock latencies require their own measurements.
