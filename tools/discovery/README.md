# MoG Discovery 1017 ordinary experiment

Use this study with the immutable released data and local index. The runner keeps a single seed-0 trajectory per ID. With no flags it checks the frozen pilot offline. The only paid command for the pilot is `python -B -m tools.discovery.runner --online`. Never invoke the older study scripts to resume this experiment.

## Environment and scope

Use the inference probe virtual environment, a dedicated owner-only `MOG_FLASH_RUN_ROOT`, the verified `MOG_BENCH_INDEX`, `PYTHONHASHSEED=0`, disabled dotenv, offline HF/Transformers and one BLAS thread. On a clean checkout create the study directory, then run `python -B -m tools.discovery.freeze` once. Preserve manifest.json when resuming. The pilot uses one Random(0) sequence in HotpotQA, 2Wiki, MuSiQue and GraphRAG-Bench order. The last draw takes two IDs each from FB, MC, MS, OE and TF. The explicit population extension flag requires a separate decision. It reuses the matching pilot IDs and is never triggered automatically.

For paid work set `MOG_DISCOVERY_KEY_FILE` to a regular 0600 file outside the study. Only the path is supplied to the process. No HTTP headers or reasoning text are stored. Prompt and visible response logs are private. Disable automatic SDK retries. A single stage has a lifetime limit of four attempts for transient errors or unusable replies. A 401, 403, quota error, model mismatch or invalid usage pauses work. A pending receipt means remote processing is unknown. Check the provider before choosing the explicit retry option. A lost HTTP reply may still be billable.

## Recovery and validation

Reissue the same pilot command after interruption. Keep the original run.json and folders together. The lock excludes competing writers. Successful exact slots are read from disk. A verified prediction only needs judgment. Completed cases are verified and skipped, including when the credential is absent. Settings, tracked runtime hashes, dependency versions and the manifest must match. Each receipt in attempts/, each prediction and verdict in cases/, run.json and session timing in sessions/ are envelopes with data and a SHA-256 digest. Use `tools.discovery.ledger.load` to validate them. Do not edit scores, remove difficult items or fill missing slots from earlier experiments.

Run `python -B -m unittest -v tools.discovery.test_metrics tools.discovery.test_runner` offline. One integration test loads the local Hotpot graph with saved replies and interrupts after prediction. Use the historical hash seed 2990 only for the legacy preflight below.

## Export and recheck

Use the study environment with no credentials. The report requires a fresh destination. Use the full-population report option only for a study that was explicitly expanded. The replay opens no API client, checks every pilot prompt against a saved successful slot and compares the result including ranks, scores and source evidence. Only wall-clock values may change.

```bash
python -B -m tools.discovery.report --out "$MOG_FLASH_RUN_ROOT/report"
python -B -m unittest -v tools.discovery.test_replay
```

The UTF-8 CSV files contain per-question scores, denominators, rollups, stage costs, response times, coverage, error types and the reference gaps. Questions, steps, routing, evidence and calls have separate JSONL streams keyed by question ID. The full request text is in the referenced private receipt. Call records contain the raw service usage plus normalized fields. Judge costs are separate. Rejected responses with usage belong to attempted spend only. Unknown usage remains unknown. The average online time includes sequential sub-answers and backoff and ends when the final response is available. Graph loading and judging are separate. Throughput uses elapsed group time including judgment. The full reference gap has limited comparability across models, sampling and historical denominators.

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
