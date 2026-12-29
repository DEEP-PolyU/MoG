"""Rank accumulated passages against the original question."""

import mog_telemetry as telemetry
from collections import Counter
from itertools import pairwise, zip_longest
from math import fsum, isfinite, log1p
import re
import unicodedata


_STOP_WORDS = frozenset(
    "a an and at by did do for from had has how in is it of on or s that the to was "
    "were what when where which who with".split()
)
_KEYWORD_WEIGHT = 0.30
_STEP_MATCH_WEIGHT = 30
_TAIL_SLOTS = 2
_STEP_HEAD = 4


def passage_identity(text):
    return " ".join(text.split())


def _terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


def _step_words(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def _rank_step(passages, terms, original_terms, other_terms, matches):
    # Terms introduced during decomposition can connect two hops even when the
    # original question never mentions the intermediate entity.
    introduced = terms - original_terms
    local_size = max(len(terms), 1)
    introduced_size = max(len(introduced), 1)

    def rank_key(item):
        rank, text = item
        words, opening = matches[text]
        local = len(words & terms) / local_size
        lead = len(opening & terms) / local_size
        new_terms = len(words & introduced) / introduced_size
        linked = min(len(words & other_terms), 2) / 2
        score = local + 0.5 * lead + 0.5 * (linked + new_terms)
        return rank - _STEP_MATCH_WEIGHT * score

    return [text for _, text in sorted(enumerate(passages), key=rank_key)]


def _admission_order(lists, ranked, slots):
    """Reserve original matches, interleave by rank, then fill any gaps."""
    eligible = set(ranked)
    order = dict.fromkeys(ranked[:slots])
    for layer in zip_longest(*lists):
        for text in layer:
            if text in eligible:
                order.setdefault(text)
    order.update(dict.fromkeys(ranked))
    return list(order)


def _evidence_anchors(question, queries, ranked, slots):
    """Find a unique acronym expansion or an unasked name shared by two passages."""
    def words(text):
        return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text))

    acronyms = {w for w in words(question) if len(w) >= 3 and w.isalpha() and w.isupper()}
    mentioned = {pair for query in (question, *queries) for pair in pairwise(_step_words(query))}
    expansions = []
    openings = {}
    tokens = {}
    for text in ranked:
        tokens[text] = seq = words(text)
        if any("".join(w[0] for w in seq[:len(term)]) == term for term in acronyms):
            expansions.append(text)
        for a, b in set(pairwise(seq[:6])):
            name = a.casefold(), b.casefold()
            if (a != b and a.istitle() and b.istitle() and name not in mentioned
                    and not _STOP_WORDS.intersection(name)):
                openings.setdefault((a, b), []).append(text)

    # Require two different openings, repetition in both texts, and an independent
    # mention in a reserved passage. Abstain if several names qualify.
    pairs = []
    for name, group in openings.items():
        if len(group) != 2 or tokens[group[0]][0] == tokens[group[1]][0]:
            continue
        if not all(sum(p == name for p in pairwise(tokens[text])) >= 2 for text in group):
            continue
        if any(text not in group and name in pairwise(tokens[text]) for text in ranked[:slots]):
            pairs.append(group)
    return (expansions if len(expansions) == 1 else []) + (pairs[0] if len(pairs) == 1 else [])


def _refine_tail(order, raw_lists, ranked, slots, k, anchors):
    """Limit changes to the last two admissions outside the reserved slots."""
    width = min(_TAIL_SLOTS, k - slots)
    core, tail = order[:k - width], order[k - width:k]
    raw = set(_admission_order(raw_lists, ranked, slots)[:k])
    agreement = [text for text in tail if text in raw]
    selected = list(dict.fromkeys([*core, *anchors, *agreement, *tail]))[:k]
    last = selected[-1]
    if last in anchors or last in agreement:
        return selected

    # Allow one near miss to displace an unprotected passage only if the
    # original question and a step's raw retrieval both favor the challenger.
    head = {text for group in raw_lists for text in group[:_STEP_HEAD]}
    if last in head:
        return selected
    positions = {text: i for i, text in enumerate(ranked)}
    for text in order[k:k + width]:
        if text in head and text not in selected and positions[text] < positions[last]:
            selected[-1] = text
            break
    return selected


class FinalPassageRanker:
    def __init__(self, original_question, chunk_id2text, embeddings, top_k):
        self.original_question = original_question
        self.chunk_id2text = chunk_id2text
        self.embeddings = embeddings
        self.top_k = top_k
        self._query_embedding = None
        self._query_terms = _terms(original_question) - _STOP_WORDS
        self._document_frequencies = Counter()
        self._scored_by_text = {}

    @property
    def query_embedding(self):
        if self._query_embedding is None:
            self._query_embedding = self.embeddings.encode_query(self.original_question)
        return self._query_embedding

    def add(self, chunk_ids):
        pending = {}
        for chunk_id in dict.fromkeys(chunk_ids):
            text = passage_identity(self.chunk_id2text.get(chunk_id, ""))
            if not text or text in self._scored_by_text or text in pending:
                continue
            if self.embeddings.get_chunk_embedding(chunk_id) is not None:
                pending[text] = chunk_id
        if not pending:
            return

        scores = self.embeddings.batch_chunk_similarity(
            query_embedding=self.query_embedding, chunk_id_list=list(pending.values()),
        )
        for text, chunk_id in pending.items():
            score = scores.get(chunk_id)
            if score is not None and isfinite(score):
                matched_terms = self._query_terms.intersection(_terms(text))
                self._scored_by_text[text] = (chunk_id, score, matched_terms)
                self._document_frequencies.update(matched_terms)

    def _rerank_steps(self, lists, step_queries):
        original_terms = set(_step_words(self.original_question)) - _STOP_WORDS
        queries = [set(_step_words(query)) - _STOP_WORDS for query in step_queries]
        all_terms = set().union(*queries)
        matches = {}
        available = set()
        for text in self._scored_by_text:
            words = _step_words(text)
            matched = all_terms.intersection(words)
            matches[text] = (matched, set(words[:10]))
            available.update(matched)

        reranked = []
        for passages, terms in zip(lists, queries, strict=True):
            local = terms & available
            other = all_terms - original_terms - terms
            scored = [text for text in passages if text in matches]
            reranked.append(_rank_step(scored, local, original_terms, other, matches))
        return reranked

    def top_ids(self, passage_lists=(), *, original_slots=4, step_queries=(), refine_tail=True):
        candidate_count = len(self._scored_by_text)
        term_weights = {
            term: log1p((candidate_count - count + 0.5) / (count + 0.5))
            for term, count in self._document_frequencies.items()
        }
        total_weight = max(fsum(term_weights.values()), 1.0)

        def rank_key(hit):
            chunk_id, similarity, matched_terms = hit
            keyword_score = fsum(term_weights[term] for term in matched_terms) / total_weight
            return -(similarity + _KEYWORD_WEIGHT * keyword_score), chunk_id

        ranked = sorted(self._scored_by_text, key=lambda text: rank_key(self._scored_by_text[text]))
        original_slots = min(original_slots, self.top_k)
        if not passage_lists or len(ranked) <= self.top_k or original_slots == self.top_k:
            telemetry.passage_order(self, passage_lists, ranked, rank_key, original_slots, ranked,
                                    set(ranked[:self.top_k]))
            return [self._scored_by_text[text][0] for text in ranked[:self.top_k]]

        # Canonical texts keep aliases from taking additional slots across steps.
        lists = [
            [passage_identity(self.chunk_id2text.get(cid, "")) for cid in group]
            for group in passage_lists
        ]
        complete = len(lists) == len(step_queries) and all(step_queries)
        groups = self._rerank_steps(lists, step_queries) if complete else lists
        order = _admission_order(groups, ranked, original_slots)
        admission, anchors = order, ()
        if complete and refine_tail:
            anchors = _evidence_anchors(self.original_question, step_queries, ranked, original_slots)
            order = _refine_tail(order, lists, ranked, original_slots, self.top_k, anchors)
        selected = set(order[:self.top_k])
        telemetry.passage_order(self, passage_lists, ranked, rank_key, original_slots, admission,
                                selected, groups, anchors)
        return [self._scored_by_text[text][0] for text in ranked if text in selected]
