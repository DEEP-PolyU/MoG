"""Budgeted graph retrieval for one sub-query."""
import mog_telemetry as telemetry
from collections import Counter, defaultdict
from dataclasses import dataclass
from math import floor
import re
from time import perf_counter
import unicodedata

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from threadpoolctl import threadpool_limits

from .conditional_index import GraphPartition, row_bits, unit_vectors


_MAX_NAME_TERMS = 12
_MAX_NAME_ROWS = 48
_COMMON_NAME_TERMS = frozenset("a an and are by for in is of the was what who".split())
_NAME_TERMS = re.compile(r"[^\W_]+")


def _name_terms(text):
    return tuple(_NAME_TERMS.findall(unicodedata.normalize("NFKC", text).casefold()))


class _HubNames:
    def __init__(self, index, hubs):
        names = defaultdict(list)
        rows = sorted({int(row) for hub in hubs for row in hub.core.entities})
        for row in rows:
            terms = _name_terms(index.node_names[index.entity_ids[row]])
            if 0 < len(terms) <= _MAX_NAME_TERMS:
                names[terms].append(row)
        self.postings = {name: (len(rows), tuple(rows[:_MAX_NAME_ROWS])) for name, rows in names.items()}

    def match(self, query_text):
        terms = _name_terms(query_text)
        mentions = []
        for start, term in enumerate(terms):
            for end in range(start + 1, min(start + _MAX_NAME_TERMS, len(terms)) + 1):
                phrase = terms[start:end]
                posting = self.postings.get(phrase)
                if posting is None or (len(phrase) == 1 and term in _COMMON_NAME_TERMS):
                    continue
                count, rows = posting
                strength = len(phrase), -count, sum(map(len, phrase))
                mentions.append((strength, start, end, rows))

        used_positions = set()
        matched_rows = set()
        for _, start, end, rows in sorted(mentions, key=lambda mention: mention[0], reverse=True):
            positions = set(range(start, end))
            if used_positions.intersection(positions):
                continue
            used_positions.update(positions)
            matched_rows.update(rows[:_MAX_NAME_ROWS - len(matched_rows)])
            if len(matched_rows) == _MAX_NAME_ROWS:
                break
        return sorted(matched_rows)


@dataclass
class ConditionalEvidence:
    entity_results: list
    chunk_results: list
    priority_chunk_ids: set[str]
    activated_experts: list
    scope: dict
    phase_times: dict


class _SubquerySearch:
    def __init__(self, index, query, settings, top_k):
        self.index = index
        self.query = query
        self.top_k = top_k
        self.total_entities = len(index.entity_ids)
        self.total_triples = len(index.triple_keys)
        self.entity_limit = floor(self.total_entities * settings.entity_budget_pct / 100)
        self.triple_limit = floor(self.total_triples * settings.triple_budget_pct / 100)
        self.adjacency_limit = floor(self.total_triples * settings.adjacency_budget_pct / 100)
        self.entity_rows = 0
        self.triple_index_rows = 0
        self.entity_bits = 0
        self.triple_bits = 0
        self.endpoint_bits = 0
        self.entity_partitions = set()
        self.triple_partitions = set()
        self.adjacent_rows = []
        self.entity_hits = {}
        self.triple_hits = {}
        self.clues = set()
        self.searches = []

    def _add_fact(self, row, score):
        head = int(self.index.triple_heads[row])
        tail = int(self.index.triple_tails[row])
        endpoints = self.endpoint_bits | (1 << head)
        if tail >= 0:
            endpoints |= 1 << tail
        if (self.entity_bits | endpoints).bit_count() > self.entity_limit:
            return
        self.endpoint_bits = endpoints
        self.clues.add(head)
        if tail >= 0:
            self.clues.add(tail)
        self.triple_hits[row] = max(score, self.triple_hits.get(row, score))

    def _expand(self, entity_row):
        rows = self.index.outgoing[entity_row]
        if not len(rows) or len(self.adjacent_rows) + len(rows) > self.adjacency_limit:
            return
        self.adjacent_rows.extend(rows.tolist())
        scores = self.index.score_adjacent(rows, self.query)
        for row, score in zip(rows, scores, strict=True):
            self._add_fact(int(row), float(score))

    def search_entities(self, view, stage, row_limit=None, *, expand=True):
        cost = len(view.entities)
        limit = self.entity_limit if row_limit is None else min(row_limit, self.entity_limit)
        scope = self.entity_bits | view.entity_bits
        if (not cost or view.entity_bits in self.entity_partitions or self.entity_rows + cost > limit
                or (scope | self.endpoint_bits).bit_count() > self.entity_limit):
            telemetry.skip(stage, view, "entities", cost,
                           "empty" if not cost else "duplicate" if view.entity_bits in self.entity_partitions
                           else "scan_limit" if self.entity_rows + cost > limit else "scope_limit")
            return False

        self.entity_partitions.add(view.entity_bits)
        self.entity_bits = scope
        self.entity_rows += cost
        self.searches.append({"stage": stage, "partition": view.name, "index": "entities", "rows": cost})
        for row, score in self.index.search_entities(view, self.query, self.top_k):
            if row not in self.entity_hits:
                self.clues.add(row)
                if expand:
                    self._expand(row)
            self.entity_hits[row] = max(score, self.entity_hits.get(row, score))
        return True

    def search_triples(self, view, stage):
        cost = len(view.triples)
        if (not cost or view.triple_bits in self.triple_partitions
                or self.triple_index_rows + cost > self.triple_limit - self.adjacency_limit):
            telemetry.skip(stage, view, "triples", cost,
                           "empty" if not cost else "duplicate" if view.triple_bits in self.triple_partitions
                           else "scan_limit")
            return False

        self.triple_partitions.add(view.triple_bits)
        self.triple_bits |= view.triple_bits
        self.triple_index_rows += cost
        self.searches.append({"stage": stage, "partition": view.name, "index": "triples", "rows": cost})
        for row, score in self.index.search_triples(view, self.query, self.top_k):
            self._add_fact(row, score)
        return True

    def scope(self, centroid_comparisons, first_experts, additional_experts):
        adjacency_count = len(self.adjacent_rows)
        triple_scan = self.triple_index_rows + adjacency_count
        triple_bits = self.triple_bits | row_bits(np.asarray(self.adjacent_rows, dtype=np.int32), self.total_triples)
        entity_scope = (self.entity_bits | self.endpoint_bits).bit_count()

        def fraction(count, total):
            return count / total if total else 0.0

        return {
            "budget_unit": "sub_query",
            "total_entities": self.total_entities,
            "total_triples": self.total_triples,
            "entity_row_limit": self.entity_limit,
            "triple_row_limit": self.triple_limit,
            "adjacency_row_limit": self.adjacency_limit,
            "entity_rows_scanned": self.entity_rows,
            "triple_index_rows_scanned": self.triple_index_rows,
            "adjacency_rows_scanned": adjacency_count,
            "triple_rows_scanned": triple_scan,
            "entity_scan_fraction": fraction(self.entity_rows, self.total_entities),
            "triple_scan_fraction": fraction(triple_scan, self.total_triples),
            "eligible_entity_count": self.entity_bits.bit_count(),
            "entities_with_endpoints_count": entity_scope,
            "eligible_triple_count": triple_bits.bit_count(),
            "entity_scope_fraction": fraction(entity_scope, self.total_entities),
            "triple_scope_fraction": fraction(triple_bits.bit_count(), self.total_triples),
            "centroid_comparisons": centroid_comparisons,
            "first_round_experts": first_experts,
            "additional_experts": additional_experts,
            "index_searches": self.searches,
        }


@dataclass(frozen=True)
class _Hub:
    core: GraphPartition
    shards: tuple[GraphPartition, ...]
    centers: np.ndarray


class ConditionalRetriever:
    def __init__(self, index, hubs, experts, settings, chunk_ids):
        self.index = index
        self.settings = settings
        self.chunk_ids = set(chunk_ids)
        semantic, structural, mixed = map(set, hubs)
        structural.difference_update(semantic)
        registered = semantic | structural | mixed
        for members in experts.values():
            registered.update(members)
        mixed = (mixed | (set(index.entity_ids) - registered)) - semantic - structural
        self.hubs = tuple(self._make_hub(name, members) for name, members in
                          (("Semantic", semantic), ("Structural", structural), ("Mixed", mixed)))
        self.hub_names = _HubNames(index, self.hubs) if settings.hub_exact_names else None
        self.experts = {
            name: self.index.partition(name, experts[name])
            for name in sorted(experts, key=self._expert_key)
        }
        self.expert_order = {name: index for index, name in enumerate(self.experts)}
        self.entity_experts = defaultdict(list)
        for name, partition in self.experts.items():
            for entity in partition.entities.tolist():
                self.entity_experts[entity].append(name)

    @staticmethod
    def _expert_key(name):
        suffix = name.rsplit("_", 1)[-1]
        return (0, int(suffix), name) if suffix.isdecimal() else (1, 0, name)

    def _make_hub(self, name, members):
        core = self.index.partition(name, members)
        rows = core.entities
        n_shards = min(len(rows), self.settings.shards_per_hub)
        if not n_shards:
            return _Hub(core, (), np.empty((0, self.index.dimension), dtype=np.float32))
        if n_shards == len(rows):
            labels = np.arange(n_shards)
        else:
            subset = np.random.default_rng(2990).choice(rows, min(len(rows), 6000), replace=False)
            model = MiniBatchKMeans(n_clusters=n_shards, n_init=1, random_state=2990,
                                    max_iter=20, batch_size=1024)
            with threadpool_limits(limits=1):
                model.fit(self.index.entity_vectors[subset])
                labels = model.predict(self.index.entity_vectors[rows])
            if len(set(labels)) == 1 and n_shards > 1:
                labels = np.arange(len(rows)) * n_shards // len(rows)

        shards, centers = [], []
        for label in range(n_shards):
            members = rows[labels == label]
            if len(members):
                shards.append(self.index.partition_by_rows(f"{name}/{label + 1}", members))
                centers.append(self.index.entity_vectors[members].mean(axis=0))
        return _Hub(core, tuple(shards), unit_vectors(np.stack(centers)))

    def _search_hub_entities(self, search, routed_shards):
        hub_cores = [hub.core for hub in self.hubs[:2]]
        if sum(len(core.entities) for core in hub_cores) <= search.entity_limit:
            for core in hub_cores:
                search.search_entities(core, "hub", expand=False)
            return

        # Oversized hubs can still seed the query, with room for both families.
        available = [shards for shards in routed_shards[:2] if shards]
        for offset, shards in enumerate(available):
            remaining = search.entity_limit - search.entity_rows
            limit = search.entity_rows + remaining // (len(available) - offset)
            for shard in shards:
                if search.search_entities(shard, "hub", row_limit=limit, expand=False):
                    break

    def _search_named_entities(self, search, query_text):
        matches = self.hub_names.match(query_text)
        part = telemetry.step()
        if part is not None:
            part["matched_entities"] = [self.index.entity_ids[r] for r in matches]
        if not matches:
            return
        rows = np.asarray(matches, dtype=np.int32)
        view = GraphPartition("Mentioned entities", rows, np.empty(0, dtype=np.int32),
                              row_bits(rows, search.total_entities), 0)
        hub_rows = sum(len(hub.core.entities) for hub in self.hubs[:2])
        row_limit = search.entity_limit
        if hub_rows <= row_limit:
            row_limit -= hub_rows
        search.search_entities(view, "mention", row_limit=row_limit, expand=False)

    def _activate(self, search, clues, stage):
        contacts = Counter(name for entity in clues for name in self.entity_experts.get(entity, ()))
        ordered = sorted(contacts, key=lambda name: (-contacts[name], self.expert_order[name]))
        active = []
        for name in ordered:
            if len(active) >= self.settings.experts_per_round:
                break
            view = self.experts[name]
            entities = search.search_entities(view, stage)
            triples = search.search_triples(view, stage)
            if entities or triples:
                active.append(name)
        return active

    def retrieve(self, query_embedding, top_k, *, query_text=None):
        started = perf_counter()
        query = unit_vectors(np.asarray(query_embedding, dtype=np.float32))
        search = _SubquerySearch(self.index, query, self.settings, top_k)
        ranked_shards = [
            [hub.shards[i] for i in np.argsort(-(hub.centers @ query), kind="stable")]
            for hub in self.hubs
        ]
        trace = telemetry.current()
        if trace is not None:
            trace["steps"].append(dict(query=query_text, skipped=[], matched_entities=[],
                                       ranked_shards=[[s.name for s in group] for group in ranked_shards]))
        if query_text and self.hub_names is not None:
            self._search_named_entities(search, query_text)
        self._search_hub_entities(search, ranked_shards)
        for entity_row in search.entity_hits:
            search._expand(entity_row)
        for family, shards in enumerate(ranked_shards):
            searched = 0
            for shard in shards:
                triples = search.search_triples(shard, "shard")
                entities = family == 2 and (triples or not len(shard.triples)) and search.search_entities(shard, "shard")
                searched += int(triples or entities)
                if searched >= self.settings.selected_shards_per_hub:
                    break
        after_hubs = perf_counter()
        hub_clues = search.clues.copy()
        first = self._activate(search, hub_clues, "expert_initial")
        after_first = perf_counter()
        additional = self._activate(search, search.clues - hub_clues, "expert_additional")
        after_additional = perf_counter()

        priority_top_k = self.settings.graph_priority_top_k

        def priority_rows(hits):
            ranked = sorted(hits, key=lambda row: (-hits[row], row))
            return set(ranked[:priority_top_k])

        priority_entities = priority_rows(search.entity_hits)
        priority_triples = priority_rows(search.triple_hits)
        evidence = [{"entity_id": self.index.entity_ids[row]} for row in sorted(search.clues)]
        chunk_ids = set()
        priority_chunk_ids = set()
        for row in search.entity_hits:
            sources = self.index.node_sources[self.index.entity_ids[row]]
            chunk_ids.update(sources)
            if row in priority_entities:
                priority_chunk_ids.update(sources)
        for row, score in search.triple_hits.items():
            evidence.append({"entity_id": self.index.triple_keys[row][0],
                             "triple": self.index.display_triple(row), "triple_similarity": score})
            sources = self.index.triple_sources[row]
            chunk_ids.update(sources)
            if row in priority_triples:
                priority_chunk_ids.update(sources)
        chunks = [{"chunk_id": chunk_id} for chunk_id in sorted(chunk_ids & self.chunk_ids)]
        stats = search.scope(sum(map(len, ranked_shards)), first, additional)
        if trace is not None:
            telemetry.step().update(entity_hits=len(search.entity_hits), triple_hits=len(search.triple_hits))
        return ConditionalEvidence(
            entity_results=evidence, chunk_results=chunks, priority_chunk_ids=priority_chunk_ids & self.chunk_ids,
            activated_experts=list(dict.fromkeys(first + additional)), scope=stats,
            phase_times={
                "hubs_and_shards": after_hubs - started,
                "first_expert_round": after_first - after_hubs,
                "additional_expert_round": after_additional - after_first,
            },
        )
