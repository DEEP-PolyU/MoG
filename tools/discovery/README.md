# Discovery compatibility checks

This branch records API and evaluation checks only. No full online benchmark was started. The previous strict 20 + 20 labels and reports remain intact.

## Scoring

`python3 -B -m tools.discovery.metrics results.jsonl --per-question scores.jsonl` recomputes scores from the saved binary judgments and complete predictions. A single input must contain one model and one dataset. The GraphRAG-Bench records must include the verified source type. Exclude exactly OE for Match and use all rows for Acc, EM and token F1. Retain the all-row Match and an independent categorical label check as diagnostics. This leaves the other three benchmarks unchanged.

## Reproducing the limited API checks

The two commands below use the Discovery OpenAI-compatible endpoint and incur API usage. Supply a private 0600 credential file outside the repository via `KEY_FILE` and one of the tested model identifiers via `MODEL_ID`. Use the project Python environment. No study questions are sent.

```bash
python -B -m tools.discovery.route_check "$KEY_FILE" "$MODEL_ID"
python -B -m tools.discovery.smoke --key-file "$KEY_FILE" "$MODEL_ID"
```

The first script checks a short output and arithmetic with thinking disabled and enabled. The second uses one invented archive lookup, synthetic context with 20 passages and 20 facts, and fixed positive and negative labels. The stages are isolated for repeatability. They use the same prompt templates as ordinary MoG. The API scripts make at most two and five calls respectively per model without SDK retries. No reasoning text is saved.

## Offline checks

The host-specific `freeze` script verifies the 4,018 released row IDs and pins graph and support file hashes. The `preflight` script reloads those graphs and replays 50 earlier trajectories per dataset using only the previous files. These checks use the environment variables from the strict study, including `MOG_FLASH_RUN_ROOT`, `MOG_BENCH_INDEX` and `PYTHONHASHSEED=2990`. They do not call external services. The model ID in the frozen manifest is the requested target, not a claim that it successfully completed inference.
