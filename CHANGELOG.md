# MoG retrieval changelog

## mog-final-evidence-v2

- Capture the actual retrieval query for each step, including prior-answer augmentation, and pass it to final evidence selection. Append each additional IRCoT query with its corresponding passage list.
- Rerank each step's existing passages for final selection. The lexical score combines local word coverage, word coverage within the first ten tokens, and terms introduced across steps. An exact score tie preserves the step's retrieval order.
- Reserve four original-question slots by default. Keep the final passage cap at 20, order the selected passages by original-question score, and use the same per-sub-query graph budgets. The v1 selection is available by setting `final_step_rerank` to `false` and `final_original_question_slots` to 6 under `retrieval`.
- Check prior-answer propagation, text aliases, the v1 fallback and the final prompt in regression tests.

## mog-final-evidence-v1

- `e7243df` reserves the highest original-question scores and fills the remaining final Top-K slots across sub-queries in retrieval rank order. The final prompt orders the selected passages by original-question score. The release uses six original-question slots and a 20-passage context. IRCoT retrieval adds its passage list to the same selection process.
- `eea09f5` finds whole entity names in the sub-query among the existing three Hubs. It uses the normal entity scorer and the current sub-query's scan budget. Any one-hop lookups use the existing triple allowance. The two Expert activation rounds use these clues along with the other Hub results.

The release loads the published graph and Expert memberships. Its retrieval-time changes preserve the separate 45% entity and triple limits per sub-query. The offline replay uses the published graphs and cached embeddings. The ordinary CLI smoke test uses a local encoder and scripted generation.
