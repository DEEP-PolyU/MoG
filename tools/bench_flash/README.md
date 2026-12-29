# GraphRAG-Bench with strict MoG 20 + 20

This experiment uses the ordinary pipeline from `mog-strict-20x20-v1` at `2c31727`. The data adapter provides complete questions and a local index. Graph construction, routing, the two 45% limits per sub-query, the original-question rerankers, the prompts in the QA pipeline and the judge implementation are unchanged. Only the single final answer uses Flash thinking. IRCoT is off.

## Data and index

- Start with the MoG release `ae11c2907a0ab30a63d6cab34e3b34c31900bd57` under the local archive. Use its DeepSeek-V3 graph in `MoGBuild_maxE50/hub_80`, schema and published text cache. The graph cache and `bench_corpus.json` differ in text length. Keep the graph-linked IDs and texts together.
- Read all five typed QA files from local GraphRAG-Bench revision `ed2f6c2e80ddbfe4f2886ac89d520ee22b1623c4`. They must also pass the MoG release file checks. Concatenate FB, MC, MS, OE and TF in that order. Match the 1,018 rows by position and require equality of stem, answer and both topic levels. No rationale enters inference. The merged JSON drops the options. Include the published choices for MC and MS and give fixed answer format cues for the four constrained tasks. Keep OE verbatim.
- Sample without replacement using Python's `random.Random(2991).sample(range(1018), 50)`. IDs use zero-based positions. An item's source line in the typed file is one-based. Keep the same rendered question in decomposition, original-question ranking, final answering and judging. Supply the reference only to the judge.
- Extract the production entity text, rendered head-relation-tail text and chunk cache text. Each `*.rows.jsonl` file stores one [key, text] pair per row in the same order as the corresponding `*.npy` matrix. A triple key contains head ID, relation and tail ID. Distinct IDs with identical token sequences keep separate rows. Local MiniLM produces normalized float32 vectors of dimension 384, with the original 256-token model limit. Exact restricted dot products use the native conditional index. The chunk manager also builds a flat inner-product FAISS index when loaded.
- Use an isolated directory for each new index. Keep partial checkpoints only with the original input and build manifests. The code checks norms, verifies direct encodings on 64 rows per type, checks SHA-256 digests and verifies row alignment before online work.

## Reproduce on the experiment host

Run in a clean checkout of this release with the local MoG archive next to `MoG_lab`. Use empty output directories for a new execution. The original environment includes the archive's `offline_round1/fetch.py` inventory and the local model under `inference_probe/work`.

```bash
umask 077
export MOG_FLASH_RUN_ROOT="$(mktemp -d /data/MoG_lab/validation/bench-run.XXXXXXXX)"
export MOG_BENCH_INDEX="$(mktemp -d /data/MoG_lab/indexes/bench-index.XXXXXXXX)"
export PYTHONHASHSEED=2990 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHON_DOTENV_DISABLED=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
py=/data/MoG_WWW2027/inference_probe/.venv/bin/python
"$py" -B -m tools.bench_flash.prepare
"$py" -B -m tools.bench_flash.sample
"$py" -B -m tools.bench_flash.encode
"$py" -B -m unittest tools.bench_flash.test_bench -v
"$py" -B -m tools.bench_flash.run
```

To reuse a verified index, set `MOG_BENCH_INDEX` to its directory and omit `prepare` and `encode`. Calling `run` without a flag verifies loading and performs one local smoke retrieval. Only the following command sends requests through the existing credential reader and consumes API credits.

```bash
"$py" -B -m tools.bench_flash.run --online
```

The runner first checks one full trajectory. Up to six workers share a locked local encoder. On restart in the same clean checkout and study directory, completed cases are reused. Within a question, the exact request body, stage and ordinal determine reuse. Every accepted stage records its prompt, returned answer, usage and request identifier. The credential and internal reasoning text are not saved. Audit and replay require only the local records.

```bash
"$py" -B -m tools.bench_flash.audit
"$py" -B -m tools.bench_flash.replay
"$py" -B -m tools.bench_flash.score "$MOG_FLASH_RUN_ROOT"
```

For offline scoring of the small portable result ZIP, run `python3 -B -m tools.bench_flash.score .` from its extracted root. Acc uses the stored binary judge. Match, EM and F1 use the existing normalized full-answer metrics. The separate label check compares case-insensitive stripped output and target on MC, MS and TF. This flags the empty normalized reference for the option A. The 95% Wilson interval is an approximate sampling summary for binary accuracy. The target comparison uses a 1.5 percentage-point tolerance and does not establish statistical equivalence. No passage recall is inferred from answers.
