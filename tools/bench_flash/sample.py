"""Freeze a seeded simple random sample. Only the task type, stem and choices enter generation."""
from collections import Counter
import json
import os
import random
from statistics import mean

from .inputs import (BASE, CHUNKS, CORPUS, DS, INDEX, OFFICIAL, QA, REV, STUDY,
                     checked, code, files, log, read, save, sha)

SEED = 2991
N = 50
KINDS = ('FB', 'MC', 'MS', 'OE', 'TF')
TASKS = {
    'TF': 'Answer only True or False.',
    'FB': 'Fill in the blank(s). Return only the missing text.',
    'MC': 'Choose one option. Return only its uppercase letter.',
    'MS': 'Select all correct options. Return only the selected uppercase letters in alphabetical order without separators.',
}
TARGETS = dict(acc=84.3, match=80.5, em=57.6, f1=74.1)


def render(kind, stem, choices):
    assert kind in KINDS and stem.strip()
    assert list(choices) == (list('ABCD') if kind in ('MC', 'MS') else [])
    lines = [stem] + [f'{key}. {text}' for key, text in choices.items()]
    if kind in TASKS:
        lines.append(TASKS[kind])
    return '\n'.join(lines)


def get_sample(*, full=False):
    data = read(QA)
    assert len(data) == 1018 and checked(QA, files[f'datasets/{DS}/{DS}.json'])
    inventory = read(OFFICIAL.parent.parent / 'official_inventory.json')
    columns = [('question', 'Question'), ('answer', 'Answer'),
               ('level1_topic', 'Level-1 Topic'), ('level2_topic', 'Level-2 Topic')]
    rows, hashes, differences = [], {}, []
    for kind in KINDS:
        path = OFFICIAL / (kind+'.jsonl')
        assert checked(path, files[f'datasets/{DS}/{kind}.jsonl'])
        hashes[path.name] = sha(path)
        for j, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
            row = json.loads(line)
            i = len(rows)
            assert all(data[i][a] == row[b] for a, b in columns), (i, kind, j)
            if row['Rationale'] != data[i]['rationale']:
                differences.append(i)
            stem, choices = row['Question'], row.get('Choices', {})
            rows.append(dict(question_id=f'{DS}_{i}', index=i, kind=kind, source_line=j, stem=stem,
                             choices=choices, question=render(kind, stem, choices), ground_truth=data[i]['answer']))
    assert len(rows) == len(data)
    indices = list(range(len(rows))) if full else random.Random(SEED).sample(range(len(rows)), N)
    selected = [rows[i] for i in indices]
    if not full:
        assert len(set(indices)) == len({x['stem'] for x in selected}) == N
    return dict(dataset=DS, base=BASE, revision=REV, qa_sha256=sha(QA),
                official=inventory['repository'], official_revision=inventory['revision'],
                matched_fields=[list(pair) for pair in columns], matched_records=len(rows), source_hashes=hashes,
                unused_rationale_differences=differences, seed=None if full else SEED, n=len(indices),
                sampling='all row IDs in release order' if full else 'random.Random(seed).sample(range(matched_records), n)',
                sample=indices, population_counts=Counter(r['kind'] for r in rows),
                counts=Counter(r['kind'] for r in selected), targets_pct=TARGETS, tolerance_pp=1.5,
                mode='plain', evidence_limits=[20,20], cap_per_subquery=0.45,
                question_format=TASKS, items=selected)


def chunk_lengths():
    rows = INDEX / 'chunk.rows.jsonl'
    assert sha(rows) == read(INDEX / 'sources.json')['rows']['chunk']['sha256']
    from models.utils.chunk_store import read_chunks
    docs = read_chunks(CHUNKS)
    with rows.open() as stream:
        assert docs == dict(json.loads(line) for line in stream)
    corpus = read(CORPUS)
    assert len(docs) == len(corpus) == 48398
    def normalize(s):
        return ' '.join(s.split())
    def join(record, first):
        body = record['text'].split('\n')[0] if first else record['text']
        return record['title'] + ' ' + body
    counts = Counter(map(normalize, docs.values()))
    def common(first):
        other = Counter(normalize(join(row, first)) for row in corpus)
        return sum((counts & other).values())
    return dict(cached_rows=len(docs), corpus_rows=len(corpus),
                graph_chunk_mean_chars=mean(len(t) for t in docs.values()),
                corpus_title_space_text_mean_chars=mean(len(join(r,False)) for r in corpus),
                whitespace_normalized_multiset_overlap_full=common(False),
                whitespace_normalized_multiset_overlap_first_line=common(True),
                corpus_sha256=sha(CORPUS), chunk_store_sha256=sha(CHUNKS))


if __name__ == '__main__':
    os.umask(0o077)
    git = code()
    sample = get_sample()
    save(STUDY / 'sample.json', sample)
    save(STUDY / 'sample_freeze.json', dict(script_sha256=sha(__file__), sample_sha256=sha(STUDY/'sample.json')))
    log(git, 'Frozen', sample['counts'], 'sha256', sha(STUDY/'sample.json'))
    lengths = chunk_lengths()
    save(STUDY / 'chunk_audit.json', lengths)
    log('Chunk store', lengths)
