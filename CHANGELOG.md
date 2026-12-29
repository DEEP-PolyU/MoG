# MoG retrieval changelog

## mog-discovery-1017-pilot-v1

- Record the runner commit 8e3f0f5 separately from offline evaluation code. The frozen seed-0 scope contains 40 unique question IDs. All 40 predictions and verdicts passed the context, request and budget checks. No full run was started.
- Add a credential-free export for both partial and complete studies. A partial-copy test counted 20 valid answers and 20 missing IDs without adding failures to the score. Separate logical stage usage, attempted spend, unavailable usage, HTTP elapsed time, backoff, graph load and concurrent throughput.
- Add an offline pilot replay with a disabled transport. Compare normalized JSON digests for in-memory triple tuples and their stored JSON arrays, excluding only variable timings. Model-facing code and prompts remain identical to the runner tag.
- The 89 sub-questions produced 209 valid receipts and 10 rate-limited attempts with unknown usage. The online stages reported 438,428 tokens plus 4,726 for judging. GraphRAG-Bench uses 8 eligible Match rows and 10 rows for other metrics.

## mog-discovery-1017-runner-v1

- Fork the API-check tag 9993d0b in a dedicated worktree. Keep the graph, shard construction, budgets, ranking, visible prompts and evaluator fixed. Add optional question-local observations for routing, candidate ranking, evidence admission, context and timing.
- Pin one seed-0 draw and one ordinary run per ID on Discovery deepseek-v4.1-flash-1017 for all four stages. Use a single Python RNG in dataset order, stratifying GraphRAG-Bench to cover all five types. The submitted PDF describes random clustering initialization in Fig. 6b without specifying a numeric seed. Seed 0 is a pilot choice. Existing fitted inputs and algorithm constants are unchanged.
- Replace the legacy client binding for this branch, disable implicit retries and provider fallback. Require a protected credential file. Store visible content and API usage, split prediction from judgment, seal each attempt, guard concurrency with a process lock and verify inputs before continuation.
- Validate question membership, model, token counts, sub-query scan and scope limits, actual prompt evidence, answer augmentation and judge references. Test interrupted calls, reply reuse, input drift, retries, fail-closed responses and judge-only recovery.

## mog-graphrag-bench-flash-v1

- Branch from `mog-strict-20x20-v1` (2c31727). Reuse the released GraphRAG-Bench KG and its cached chunk text. Build resumable, aligned, locally encoded normalized matrices for entities, triples and passages. Write completed matrices sequentially.
- Restore the typed question records and choice texts by validating all 1,018 stems, answers and two topic fields against the merged data. Freeze a simple random 50-question sample with seed 2991 before running the ordinary Flash mode.
- Keep the original 45% per-sub-query budgets, question-level 20 + 20 selection, reasoning and judging settings. Add request auditing, a fully offline replay with the saved model outputs and a separate label diagnostic in [tools/bench_flash](tools/bench_flash/README.md).

## mog-strict-20x20-v1

- Start from `mog-flash-answer-v1` (859cab4). Set the default original-question context to at most 20 distinct passages and 20 distinct triples, separately. The shared limit may be lowered for smaller contexts.
- Preserve the v3 passage ranker. Use the original question and local sentence encoder to score the deduplicated, rendered triples by cosine similarity. Resolve ties by text. Keep the full candidate pool across IRCoT steps and apply both limits to each updated context. Exclude the separate path block from original-question contexts.
- Record the selected facts and passage IDs after every update. Candidate counts remain separate. The graph, per-step retrieval, 45% budgets, previous-answer augmentation and Flash prompt options are unchanged.

## mog-flash-answer-v1

- Add the optional `retrieval.flash_final_reasoning` setting for `deepseek-v4.1-flash-1017`. Ordinary final answers cross-check the question's links and use the model's thinking mode on a single request.
- Keep thinking disabled for decomposition, sub-answers, judging and IRCoT under this setting. Use the ordinary model and prompt defaults when the setting is disabled.
- Retain the v3 evidence selection and graph limits. The final-answer variant was first evaluated against archived contexts from the fresh 3 × 50 Flash run.

## mog-flash-eval-v1

- Add a separate offline evaluation package under `tools/flash_eval` based on `mog-final-evidence-v3` (`cfae60e`). Retrieval, prompts and graph configuration are unchanged.
- Score archived answers, grouped supporting evidence, step budgets, token stages and paired accuracy differences. Keep fixed-trajectory replay results separate from actual generation.
- Check 6,000 archived predictions against the 15 published answer metrics and test error handling for missing labels, unpaired IDs and duplicate requests. See [the protocol](tools/flash_eval/README.md).

## mog-final-evidence-v3

- Branch from `mog-final-evidence-v2` (`d4132bb`). Limit changes to the last two admission slots before final sorting. Keep the four original-question slots, the cap of 20 and the original-question display order.
- Prioritize unambiguous acronym expansions and pairs of passages corroborated by a separate original-question match. Protect agreement with raw interleaving and require a higher original-question score for a near miss to replace a weaker tail passage.
- Apply the same rule after each IRCoT retrieval. The stored graph, routing, separate 45% budgets, per-step contexts, previous-answer augmentation and prompts are unchanged.
- Add the boolean `retrieval.final_refine_tail` switch. Disable it to recover v2 under the default configuration. Test the fallback, incomplete queries, alias handling, small contexts, ambiguous names, and ranking checks.
- In a fixed replay of 50 MuSiQue questions, complete coverage rose from 36 to 42 without IRCoT and 37 to 43 with saved IRCoT queries. This sample guided development. The effect on generated answers and new IRCoT trajectories is unknown.

## mog-final-evidence-v2

- Capture the actual retrieval query for each step, including prior-answer augmentation, and pass it to final evidence selection. Append each additional IRCoT query with its corresponding passage list.
- Rerank each step's existing passages for final selection. The lexical score combines local word coverage, word coverage within the first ten tokens, and terms introduced across steps. An exact score tie preserves the step's retrieval order.
- Reserve four original-question slots by default. Keep the final passage cap at 20, order the selected passages by original-question score, and use the same per-sub-query graph budgets. The v1 selection is available by setting `final_step_rerank` to `false` and `final_original_question_slots` to 6 under `retrieval`.
- Check prior-answer propagation, text aliases, the v1 fallback and the final prompt in regression tests.

## mog-final-evidence-v1

- `e7243df` reserves the highest original-question scores and fills the remaining final Top-K slots across sub-queries in retrieval rank order. The final prompt orders the selected passages by original-question score. The release uses six original-question slots and a 20-passage context. IRCoT retrieval adds its passage list to the same selection process.
- `eea09f5` finds whole entity names in the sub-query among the existing three Hubs. It uses the normal entity scorer and the current sub-query's scan budget. Any one-hop lookups use the existing triple allowance. The two Expert activation rounds use these clues along with the other Hub results.

The release loads the published graph and Expert memberships. Its retrieval-time changes preserve the separate 45% entity and triple limits per sub-query. The offline replay uses the published graphs and cached embeddings. The ordinary CLI smoke test uses a local encoder and scripted generation.
