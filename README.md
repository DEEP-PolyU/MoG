# MoG: Mixture of Experts for Graph-based Retrieval-Augmented Generation

This is the official codebase for **MoG**. It organizes knowledge into **always-on hub graphs** and **sparsely activated expert graphs**, and uses a **topology-aware router** to confine retrieval to a focused evidence subspace — achieving state-of-the-art performance on multi-hop complex reasoning with LLMs.

<p align="center">
  <img src="content/MoG_main.png" alt="MoG framework" width="92%"/>
</p>

## Current experimental configuration

This branch uses `retrieval.final_context_top_k=20` as a separate ceiling for each type of original-question evidence. It reranks the triples returned by the steps against the original question, preserving the existing passage selection. Every IRCoT update applies both caps again. A short candidate list is never padded. Inspect `original_question_contexts` and `final_triples` in retrieval results to audit the evidence actually presented.

For the Flash study, use `MoGConditionalRetrieval`, model `deepseek-v4.1-flash-1017`, and `--override '{"retrieval":{"flash_final_reasoning":true}}'`. The single ordinary answer uses Flash thinking. Decomposition, sub-answers, IRCoT and judging use disabled thinking. See [the change history](CHANGELOG.md) for the historical versions.

## Highlights

- **Hub + Expert dual view of a KG.** Hubs capture broadly useful, structurally central knowledge; experts capture domain-specific, semantically coherent subsets — entities can belong to multiple hubs/experts.
- **Topology-aware router.** The router uses retrieved entities, their KG neighbors, and expert membership to activate a small subset of experts per (sub-)query for focused retrieval.
- **SOTA on multi-hop QA with LLMs.** On the most challenging MuSiQue, MoG yields **>20% relative improvement** over the strongest GraphRAG baselines.

## Repository Layout

```
mog/
├── main.py                     # Entry: KG preprocess / MoG build / retrieval
├── run.sh                      # Reference commands for demo / 2wiki / hotpot / musique
├── config/mog_config.yaml      # All hyper-parameters and dataset paths
├── llm.env                     # LLM_MODEL / LLM_BASE_URL / LLM_API_KEY
├── models/
│   ├── constructor/            # KG extraction, hub & expert graph construction
│   ├── retriever/              # Topology-aware router + retrieval
│   └── utils/
├── schemas/                    # Per-dataset schemas
└── content/                    # Figures and paper
```
## Setup

```bash
conda create -n mog python=3.10 -y
conda activate mog
pip install -r requirements.txt
python -m spacy download en_core_web_lg
```

Configure your LLM in `llm.env`. We use deepseek-v3-0324 by default:

```ini
LLM_MODEL=deepseek-chat          # deepseek-v3-0324
LLM_BASE_URL=https://api.deepseek.com/v1
LLM_API_KEY=sk-xxx
```

You can also use OpenAI models, e.g. GPT-4o-mini:

```ini
LLM_MODEL=gpt-4o-mini
LLM_BASE_URL=https://api.openai.com/v1
LLM_API_KEY=sk-xxx
```

## Datasets & Pre-built Artifacts


We use the same public datasets (HotpotQA, 2Wiki, MuSiQue, and GraphRAG-Bench) from baselines [HippoRAG2](https://github.com/osu-nlp-group/hipporag) and [Youtu-GraphRAG](https://github.com/TencentCloudADP/youtu-graphrag). We release the related files on Hugging Face:

| Folder | Content | Link |
|---|---|---|
| `datasets/` | Raw corpora & QA splits for `demo / hotpot / 2wiki / musique` | [HF datasets/](https://huggingface.co/datasets/noel7Y/mog-graphrag/tree/main/datasets) |
| `output/`   | Pre-extracted KGs, hub/expert graphs, FAISS indices | [HF output/](https://huggingface.co/datasets/noel7Y/mog-graphrag/tree/main/output) |

One-line download (places `datasets/` and `output/` at the repo root, matching `config/mog_config.yaml`):

```bash
huggingface-cli download noel7Y/mog-graphrag \
  --repo-type dataset --local-dir . --local-dir-use-symlinks False
```

The prebuilt graphs and chunk files can be used for retrieval and QA. The first run builds a versioned local index for the selected graph, chunk store, and embedding model. Keep graph and chunk files from the same release.

## Quick Start

The pipeline has three stages. Below uses the small `demo` dataset; replace with `hotpot / 2wiki / musique` for the full benchmarks (see `run.sh`).

```bash
# 1) Extract a base KG from the corpus
python main.py --config config/mog_config.yaml \
  --override '{"triggers": {"constructor_trigger": true, "retrieve_trigger": false}}' \
  --datasets demo --construction_mode KGPreprocess

# 2) Build hub graphs + cluster experts on top of the KG
python main.py --config config/mog_config.yaml \
  --override '{"triggers": {"constructor_trigger": true, "retrieve_trigger": false}}' \
  --datasets demo --construction_mode MoGBuild

# 3) Retrieve & answer (vanilla MoG)
python main.py --config config/mog_config.yaml \
  --override '{"triggers": {"constructor_trigger": false, "retrieve_trigger": true}}' \
  --datasets demo --construction_mode MoGBuild --retrieval_mode MoGRetrieval

# 3') Or with iterative reflection CoT
python main.py --config config/mog_config.yaml \
  --override '{"triggers": {"constructor_trigger": false, "retrieve_trigger": true}}' \
  --datasets demo --construction_mode MoGBuild --retrieval_mode MoGRetrieval_irCoT-5
```

For the prebuilt release shown above, use `--construction_mode MoGBuild_maxE50` in step 3 or 3' to match the release directory. Construction is enabled by the explicit overrides in steps 1 and 2.

## Conditional graph retrieval per sub-query

```bash
python main.py --config config/mog_config.yaml \
  --datasets musique --construction_mode MoGBuild_maxE50 \
  --retrieval_mode MoGConditionalRetrieval
```

The semantic Hub and the non-overlapping structural Hub supply entity hits. Exact entity names mentioned in a sub-query can supply additional clues from the existing three Hubs. Matching uses normalized whole names, favors longer and less ambiguous names, and submits at most 48 entity rows to the same budget. The name lookup uses the loaded graph and needs no extra model. Set `retrieval.conditional.hub_exact_names: false` to disable it.

Each of the semantic, structural, and Mixed families has up to 36 shards. A sub-query uses centroid similarity to select up to six shards per family for triple search. Experts can supply either type of hit in two rounds. One-hop evidence comes from entity hits and has its own allowance within the triple budget.

Each retrieval call creates a fresh budget. Both rounds and any one-hop expansion share that call's limits. Subsequent sub-queries and IRCoT queries get fresh limits. The defaults in `retrieval.conditional` cap entity and triple scans separately at 45% of the full graph counts, with 1% of all triple rows reserved for adjacency visits. The entity scope also includes accepted triple endpoints. Shard centroids are counted separately from graph rows.

The final ranking gives priority to passages linked to the 20 highest-scoring entity hits and the 20 highest-scoring triple hits. It orders those passages by query similarity and fills remaining positions from the other retrieved passages by the same score. Text aliases share the same priority. Set `graph_priority_top_k: 0` under `retrieval.conditional` to use passage similarity across the entire candidate pool.

`MoGRetrieval` runs the original routing. Add `_irCoT-5` to the conditional mode to run IRCoT. Both modes read the same prebuilt graph and chunks. The conditional mode encodes the graph's distinct triples once into a versioned local matrix, then scores only the rows admitted to each query. The detailed QA output includes `search_scope_by_step` with scan limits, actual row counts, coverage, and the selected partitions.

## Original-question passages for generation

Each sub-question retrieves and uses its own evidence to produce a sub-answer. MoG merges these passages and deduplicates IDs and texts after normalizing whitespace. It scores each passage by cosine similarity to the original question plus 0.30 times its normalized overlap with informative question terms. Each term's weight is based on its frequency in the merged pool.

The answer prompt takes up to `retrieval.final_context_top_k` passages, which defaults to 20 and applies separately from the per-retrieval `retrieval.top_k`. It reserves the four highest-scoring passages for the original question. MoG fills the remaining slots by taking one rank at a time across the sub-queries, skipping any passage already included. If those lists run out, it fills the remaining slots by the original-question score. The selected passages appear in descending original-question score order. The prompt also includes sub-answers and deduplicated graph triples and paths.

With `retrieval.final_step_rerank` enabled, MoG orders each step's candidates for this selection using the actual retrieval query, including any previous answer used to augment it. It scores term overlap with the passage and its opening, giving extra weight to terms introduced in the current or other steps. A passage can move up when it links two steps. This only uses text from the queries and their retrieved passages. Sub-answer generation uses each step's original retrieval order.

The default `retrieval.final_refine_tail` keeps the first 18 admissions at a cap of 20. Before sorting for display it can replace at most two passages. Reserved original-question slots are always protected. A unique acronym expansion or two corroborating passages about the same unmentioned name have priority. The name must occur in two different openings, repeat in both texts, and appear in a separate reserved passage. These two heuristics use English capitalization. Among the remaining tail passages, MoG prefers those also selected by interleaving the raw step lists. One of the next two candidates can replace an unprotected tail passage if it is in a raw step's first four, the incumbent is outside all such groups, and the challenger ranks higher for the original question.

Set `retrieval.final_refine_tail` to `false` to restore v2 with the other defaults. Missing step queries or disabling step reranking bypasses this refinement. No extra graph search, embedding request or generation is involved.

Set `retrieval.final_step_rerank` to `false` and `retrieval.final_original_question_slots` to 6 to reproduce the v1 selection. Set the number of original-question slots to the final Top-K or higher to select all passages by the original-question score alone.

During IRCoT, newly retrieved passages join the same pool. MoG reuses the original-question embedding and earlier cosine scores, updates term frequencies, and presents the current Top-K in each reasoning or final-answer context. The detailed retrieval JSONL stores `final_chunk_ids` and `final_chunk_contents` in prompt order. The existing `retrieved_chunks` field records the full union of retrieved IDs.

For `deepseek-v4.1-flash-1017`, set `retrieval.flash_final_reasoning` to `true` to use the evidence synthesis instruction and enable model thinking in the ordinary final-answer request. This is a single generation request on the selected passages. The setting uses explicit disabled thinking for the other stages, including IRCoT. The default is off. To turn it on through the CLI, pass `--override '{"retrieval":{"flash_final_reasoning":true}}'` with the conditional retrieval mode and the corresponding Flash endpoint configuration.

## Run outputs and resume

By default, each QA run writes a new result and retrieval file under `output/<project>/results/<construction_mode>/hub_<percentile>/`. Each run also records its code revision, input fingerprints and model settings.

Pass `--resume /path/to/run_results.jsonl` for one dataset to resume a compatible run. Keep its `*_run.json` manifest and paired file in `retrieved_contents/`. MoG copies complete question records into the new run and recomputes totals from those records. The published historical JSONL files remain readable as result data.

Graph construction writes chunk text as JSONL with stable IDs. Retrieval also reads the published legacy text files, including multiline passages. New graphs record a checksum for their chunk store. Use a separate output directory for a fresh build when keeping an earlier graph available for comparison.


## Main Results (DeepSeek-V3)

Multi-hop QA accuracy (LLM-Acc / Match-Acc); best in **bold**, runner-up <ins>underlined</ins>.

| Method | HotpotQA | 2Wiki | MuSiQue |
|---|---|---|---|
| HippoRAG2          | 81.8 / 70.2 | 77.3 / <ins>82.5</ins> | 50.8 / 38.3 |
| Youtu-GraphRAG     | 83.7 / 71.6 | 72.8 / 77.6 | 51.4 / 40.5 |
| Youtu-GraphRAG-IRCoT | <ins>86.5</ins> / <ins>72.8</ins> | <ins>85.5</ins> / 78.9 | <ins>53.6</ins> / <ins>42.0</ins> |
| **MoG (ours)**         | 86.7 / 73.6 | 85.7 / 83.2 | **66.0** / **54.1** |
| **MoG-IRCoT (ours)**   | **87.8** / **77.4** | **88.4** / **88.1** | **67.2** / **54.1** |

→ Up to **+25.4%** relative LLM-Acc and **+28.8%** relative Match-Acc on MuSiQue. See the paper for full tables (incl. GPT-4o-mini, ablations and efficiency analysis).

<!-- ## Citation

```bibtex
@article{mog2026,
  title   = {MoG: Mixture of Experts for Graph-Augmented Complex Reasoning},
  author  = {Anonymous},
  year    = {2026},
  note    = {Preprint}
}
``` -->

## Acknowledgements

We build on the GraphRAG line of work, particularly [Youtu-GraphRAG](https://github.com/TencentCloudADP/youtu-graphrag) and [HippoRAG2](https://github.com/osu-nlp-group/hipporag). Thanks to the open-source community.

## License

Released under the [MIT License](LICENSE).
