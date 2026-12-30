from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import isfinite, log1p
from pathlib import Path
import json
import re

_WORD = re.compile(r"[^\W_]+")
_STOP = frozenset(
    ("a an and are as at be been before by did do does for from had has have how i if in into is it its "
     "last many me most much of on or our same she some than that the their them then there these they this "
     "those to under up was were what when where which who whom whose why will with would you your name named "
     "around about according after also any can could first following later over such two very").split()
)
_IGNORE_ANSWERS = frozenset(("unknown", "no", "yes", "answer", "none", "unable", "cannot"))
_PROFILES = (
    (1, .04, .56, .19, .06, .10, .28, .13),
    (1, .055, .24, .38, .075, .08, .15, .10),
    (1, .06, .45, .13, .06, .07, 0, 0),
    (1, .06, 0, 0, 0, 0, 0, 0),
    (1, .05, .42, .16, .08, .10, .07, .30),
)
FEATURE_VERSION = 1
FEATURE_COUNT = 46
TOP_K = 20
PREFIX = 4


def _words(text):
    return _WORD.findall(text.casefold())


def _normalize(text):
    return " ".join(text.split())


def _query_terms(tokens, idf):
    weights = {term: idf.get(term, 5.0) for term in tokens}
    return weights, 1 / sum(weights.values()) if weights else 0


def _overlap(words, weighted):
    weights, scale = weighted
    return sum(weights[term] for term in weights.keys() & words) * scale


def _phrases(tokens):
    return {
        f" {first} {second} " for first, second in zip(tokens, tokens[1:])
        if first not in _STOP and second not in _STOP and min(len(first), len(second)) > 1
    }


def _answer_terms(answer):
    tokens = _words(answer)
    words = set(tokens) - _STOP
    if not words or len(tokens) > 8 or words & _IGNORE_ANSWERS:
        return "", frozenset()
    return " " + " ".join(tokens) + " ", words


def _answer_coverage(words, text, answer_info):
    phrase, specific = answer_info
    if not phrase:
        return 0.0
    return 1.0 if phrase in text else 0.45 * len(words & specific) / len(specific)


@dataclass(frozen=True)
class CoverageWeights:
    trees: tuple
    bias: float

    def __post_init__(self):
        if not self.trees or not isfinite(self.bias):
            raise ValueError("Invalid coverage weights")
        for tree in self.trees:
            if not tree:
                raise ValueError("Coverage tree has no root")
            for index, node in enumerate(tree):
                if len(node) == 1 and isfinite(node[0]):
                    continue
                if len(node) != 4:
                    raise ValueError("Invalid coverage node")
                feature, threshold, left, right = node
                if (type(feature) is not int or not 0 <= feature < FEATURE_COUNT
                        or not isfinite(threshold)
                        or any(type(child) is not int or not index < child < len(tree) for child in (left, right))):
                    raise ValueError("Invalid coverage split")

    @classmethod
    def from_file(cls, path):
        data = json.loads(Path(path).read_bytes())
        if data["feature_version"] != FEATURE_VERSION or data.get("kind") != "gradient_boosted_trees":
            raise ValueError("Coverage weights use another feature version")
        return cls(tuple(tuple(tuple(node) for node in tree) for tree in data["trees"]), data["bias"])

    def score(self, features):
        value = self.bias
        for tree in self.trees:
            node = tree[0]
            while len(node) == 4:
                column, limit, left, right = node
                node = tree[left if features[column] <= limit else right]
            value += node[0]
        return value


class CoverageSelector:
    def __init__(self, passages, weights):
        self.weights = weights
        self.identities = {cid: _normalize(text) for cid, text in passages.items()}
        self.documents = {}
        frequencies = Counter()
        for text in set(self.identities.values()):
            sequence = _words(text)
            tokens = set(sequence) - _STOP
            self.documents[text] = (tokens, set(sequence[:12]) - _STOP, " " + " ".join(sequence) + " ")
            frequencies.update(tokens)
        size = len(self.documents)
        self.idf = {term: log1p((size - count + .5) / (count + .5))
                    for term, count in frequencies.items()}

    def compact_step(self, rows, incumbent):
        graph_order, semantic = {}, {}
        for row in rows:
            graph_order.setdefault(self.identities[row["id"]], row["id"])
        for row in sorted(rows, key=lambda row: (-row["score"], row["id"])):
            semantic.setdefault(self.identities[row["id"]], row["id"])
        keep = set(list(graph_order.values())[:160]) | set(list(semantic.values())[:80]) | set(incumbent)
        return [(row["id"], round(row["score"], 7), int(row["priority"]))
                for row in rows if row["id"] in keep]

    def _step_features(self, original, question, previous, answer, candidates):
        question_tokens = _words(question)
        local = _query_terms(set(question_tokens) - _STOP, self.idf)
        phrases = _phrases(question_tokens)
        bridge = _query_terms(set(previous[1]), self.idf)
        output = {}
        for route_rank, (cid, dense, graph) in enumerate(candidates, 1):
            text = self.identities[cid]
            if text in output:
                continue
            tokens, heading, body = self.documents[text]
            here = _overlap(tokens, local)
            lead = _overlap(heading, local)
            mention = _answer_coverage(tokens, body, answer)
            predecessor = .55 * _answer_coverage(tokens, body, previous) + .45 * _overlap(tokens, bridge)
            pair = sum(phrase in body for phrase in phrases) / len(phrases) if phrases else 0.0
            main = (dense, graph, here, lead, _overlap(tokens, original), pair, mention, predecessor)
            profile = tuple(sum(a*b for a, b in zip(main, w, strict=True)) for w in _PROFILES)
            output[text] = (cid, route_rank, main, profile)
        return output

    def _candidates(self, question, sub_questions, answers, raw_steps, initial, incumbent, original_scores):
        entries = defaultdict(list)
        priorities = defaultdict(list)
        old_first = {self.identities[cid]: cid for cid in incumbent}
        old_original = {self.identities[cid]: (cid, score) for cid, score in original_scores.items()}
        representative = {key: value[0] for key, value in old_original.items()}
        representative.update(old_first)
        for step in initial:
            for rank, cid in enumerate(step, 1):
                text = self.identities[cid]
                priorities[text].append(rank)
                representative.setdefault(text, cid)
        original = _query_terms(set(_words(question)) - _STOP, self.idf)
        preceding = ("", frozenset())
        for sub_question, response, candidates in zip(sub_questions, answers, raw_steps, strict=True):
            current = _answer_terms(response)
            rows = self._step_features(original, sub_question, preceding, current, candidates)
            preceding = current
            if not rows:
                continue
            ranks = []
            for i in range(len(_PROFILES)):
                order = sorted(rows, key=lambda text: (-rows[text][3][i], representative.get(text, rows[text][0])))
                ranks.append({text: position for position, text in enumerate(order, 1)})
            maximum = max(row[3][0] for row in rows.values())
            for text, (cid, route, relevance, values) in rows.items():
                cid = representative.get(text,cid)
                positions = [r[text] for r in ranks]
                if route > 120 and min(positions) > 30 and cid not in original_scores:
                    continue
                dense, graph, local, lead, similarity, pair, own, previous = relevance
                vector = (*relevance, 1 / (7 + route), *(1 / (4 + position) for position in positions),
                          local * own, local * previous, lead * own, local * dense, values[0] - maximum)
                entries[text].append((cid, array("f", vector), values[0]-maximum))
        for text, rows in entries.items():
            strongest = max(rows, key=lambda row: row[2])
            vectors = [row[1] for row in rows]
            original_value = old_original.get(text, (None, 0.0))[1]
            raw_positions = priorities.get(text, ())
            cold = (log1p(len(self.documents[text][0])), log1p(len(sub_questions)),
                    1 / (5 + min(raw_positions, default=999)), len(raw_positions),
                    int(text in old_original), original_value, int(text in old_first), len(vectors))
            features = array("f", [*map(max, zip(*vectors, strict=True)), *strongest[1], *cold])
            yield old_first.get(text, representative.get(text, strongest[0])), features

    def select(self, question, sub_questions, answers, raw_steps, initial, incumbent, original_scores,
               *, trace_is_compact=False):
        incumbent = list(incumbent)
        if len(incumbent) != TOP_K:
            return incumbent
        if not len(sub_questions) == len(answers) == len(raw_steps) == len(initial) or not sub_questions:
            raise ValueError("Sub-query evidence does not align")
        if not trace_is_compact:
            raw_steps = [self.compact_step(rows, old_chunk_ids) for rows, old_chunk_ids in zip(raw_steps, initial, strict=True)]
        scores = {cid: self.weights.score(features) for cid, features in
                  self._candidates(question, sub_questions, answers, raw_steps, initial, incumbent, original_scores)}
        if set(incumbent) - scores.keys():
            raise ValueError("The incumbent contains passages outside recorded candidates")
        order = sorted(scores, key=lambda cid: (-scores[cid], cid))
        return list(dict.fromkeys((*incumbent[:PREFIX], *order)))[:TOP_K]

    def from_retrieval_trace(self, prediction):
        return self.select(
            prediction["question"], prediction["sub_questions"], prediction["sub_answers"],
            [step["chunk_ranking"] for step in prediction["telemetry"]["steps"]],
            [step["chunks"] for step in prediction["sub_retrieval"]],
            prediction["final_chunk_ids"],
            {item["id"]: item["original_score"] for item in prediction["telemetry"]["passages"]},
        )
