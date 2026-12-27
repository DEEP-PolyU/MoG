"""Rank accumulated passages against the original question."""

from collections import Counter
from math import fsum, isfinite, log1p
import re


_STOP_WORDS = frozenset(
    "a an and at by did do for from had has how in is it of on or s that the to was "
    "were what when where which who with".split()
)
_KEYWORD_WEIGHT = 0.30


def passage_identity(text):
    return " ".join(text.split())


def _terms(text):
    return set(re.findall(r"[^\W_]+", text.casefold()))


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

    def top_ids(self):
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

        ranked = sorted(self._scored_by_text.values(), key=rank_key)
        return [chunk_id for chunk_id, _, _ in ranked[:self.top_k]]
