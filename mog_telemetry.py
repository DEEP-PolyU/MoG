"""Optional, question-local observations. No I/O or model dependencies."""
from contextlib import contextmanager
from contextvars import ContextVar

_active = ContextVar("mog_telemetry", default=None)


@contextmanager
def capture():
    record = {"steps": [], "decomposition": {"parser": "json_repair", "fallback": False}}
    token = _active.set(record)
    try:
        yield record
    finally:
        _active.reset(token)


def current():
    return _active.get()


def step():
    trace = current()
    if trace is not None and trace["steps"]:
        return trace["steps"][-1]


def skip(stage, view, kind, rows, reason):
    part = step()
    if part is not None:
        part["skipped"].append(dict(stage=stage, partition=view.name, index=kind, rows=rows, reason=reason))


def passage_order(ranker, lists, ranked, key, slots, admission, selected, groups=(), anchors=()):
    trace = current()
    if trace is None:
        return
    aliases = {}
    for i, group in enumerate(lists, 1):
        for j, cid in enumerate(group, 1):
            text = " ".join(ranker.chunk_id2text[cid].split())
            aliases.setdefault(text, []).append(dict(step=i, rank=j, id=cid))
    reranked = {}
    for i, group in enumerate(groups, 1):
        for j, text in enumerate(group, 1):
            reranked.setdefault(text, []).append([i, j])
    initial = {t: i for i, t in enumerate(admission, 1)}
    final = {t: i for i, t in enumerate((t for t in ranked if t in selected), 1)}
    rows = []
    for i, text in enumerate(ranked, 1):
        hit = ranker._scored_by_text[text]
        prior = initial[text] <= ranker.top_k
        if text not in final:
            why = "tail_displaced" if prior else "outside_top_k"
        elif not groups:
            why = "original_order"
        elif i <= slots:
            why = "original_reserved"
        elif prior:
            why = "interleaved"
        else:
            why = "tail_added"
        rows.append(dict(id=hit[0], sources=aliases.get(text, []), step_ranks=reranked.get(text, []),
                         similarity=float(hit[1]), original_score=float(-key(hit)[0]), original_rank=i,
                         admission=initial[text], anchor=text in anchors, final_rank=final.get(text), reason=why))
    trace["passages"] = rows
