"""Rank only the triples returned by this question's retrieval steps."""
import mog_telemetry as telemetry
import torch
from torch.nn.functional import cosine_similarity


class FinalTripleRanker:
    """Score each distinct rendered fact once against the original question."""

    def __init__(self, passages):
        self.passages = passages
        self._candidates = {}
        self._scores = {}

    def add(self, triples):
        for triple in triples:
            identity = " ".join(triple.split())
            if identity:
                self._candidates.setdefault(identity, triple)

    def top_triples(self):
        if len(self._candidates) < 2:
            if telemetry.current() is not None:
                telemetry.current()["facts"] = [dict(text=t, score=None) for t in self._candidates.values()]
            return list(self._candidates.values())
        pending = [text for text in self._candidates if text not in self._scores]
        if pending:
            # Score the exact fact as displayed, including punctuation in names.
            # Do not parse comma-separated fields or search the graph again.
            query = self.passages.query_embedding
            vectors = self.passages.embeddings.qa_encoder.encode(
                pending, convert_to_tensor=True, device=query.device, show_progress_bar=False,
            )
            scores = cosine_similarity(vectors, query.reshape(1, -1), dim=1)
            if not torch.isfinite(scores).all():
                raise ValueError("Non-finite final triple score")
            self._scores.update(zip(pending, scores.tolist(), strict=True))
        ranked = sorted(self._scores, key=lambda text: (-self._scores[text], text))
        if telemetry.current() is not None:
            telemetry.current()["facts"] = [dict(text=self._candidates[t], score=self._scores[t]) for t in ranked]
        return [self._candidates[text] for text in ranked[:self.passages.top_k]]
