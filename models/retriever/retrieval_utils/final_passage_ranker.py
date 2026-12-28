"""Rank accumulated passages against the original question."""

from collections import Counter
from itertools import zip_longest
from math import fsum, isfinite, log1p
import re
import unicodedata


_STOP_WORDS = frozenset(
    "a an and at by did do for from had has how in is it of on or s that the to was "
    "were what when where which who with".split()
)
_KEYWORD_WEIGHT = 0.30
_STEP_MATCH_WEIGHT = 30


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

        if self._query_embedding is None:
            self._query_embedding = self.embeddings.encode_query(self.original_question)
        scores = self.embeddings.batch_chunk_similarity(
            query_embedding=self._query_embedding, chunk_id_list=list(pending.values()),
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

    def top_ids(self, passage_lists=(), *, original_slots=4, step_queries=()):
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

        ranked = [chunk_id for chunk_id, _, _ in sorted(self._scored_by_text.values(), key=rank_key)]
        original_slots = min(original_slots, self.top_k)
        if not passage_lists or len(ranked) <= self.top_k or original_slots == self.top_k:
            return ranked[:self.top_k]

        # Canonical texts keep aliases from taking additional slots across steps.
        lists = [
            [passage_identity(self.chunk_id2text.get(cid, "")) for cid in group]
            for group in passage_lists
        ]
        if len(lists) == len(step_queries) and all(step_queries):
            lists = self._rerank_steps(lists, step_queries)

        # Reserve the best matches to the original question, then take one rank at a time
        # across sub-queries and skip passages already selected.
        selected = set(ranked[:original_slots])
        for layer in zip_longest(*lists):
            for text in layer:
                if text in self._scored_by_text:
                    selected.add(self._scored_by_text[text][0])
                if len(selected) == self.top_k:
                    break
            if len(selected) == self.top_k:
                break
        for chunk_id in ranked:
            if len(selected) == self.top_k:
                break
            selected.add(chunk_id)
        return [chunk_id for chunk_id in ranked if chunk_id in selected]
