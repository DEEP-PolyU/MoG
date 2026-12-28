"""Offline scoring of complete answers and evidence. No model or network dependencies."""
from collections import Counter
from math import floor, isfinite
import random
import re
from statistics import mean
import string

PROTOCOL = "mog-flash-eval-v1"
SCOPE = ("entity_scan_fraction", "triple_scan_fraction", "entity_scope_fraction", "triple_scope_fraction")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def normalize(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(?:a|an|the)\b", " ", text).split())


def answer_metrics(row):
    """Mirror the submitted evaluation: stored judge, normalized substring, equality and token F1."""
    require(type(row["correct"]) is int and row["correct"] in (0, 1), "Missing binary judgment")
    ref = row["ground_truth"]
    references = [ref] if isinstance(ref, str) else ref
    require(isinstance(references, list) and references, "Missing references")
    refs = [normalize(r) for r in references]
    answer = normalize(row["generated_answer"])
    pred = Counter(answer.split())

    def f1(ref):
        gold = Counter(ref.split())
        size = sum(pred.values()) + sum(gold.values())
        return 2 * sum((pred & gold).values()) / size if size else 1.0

    return dict(acc=row["correct"], match=int(any(g in answer for g in refs)),
                em=int(answer in refs), f1=max(map(f1, refs)))


def evidence_metrics(selected, pool, groups, *, k=20, relevant=None):
    """Count support groups once. A separate complete relevance annotation is needed for noise."""
    chosen, pool = set(selected), set(pool)
    require(0 < len(chosen) == len(selected) <= k and chosen <= pool, "Invalid selected passages")
    require(groups and all(g for g in groups), "Missing support annotations")
    aliases = [set(g) for g in groups]
    require(len(set.union(*aliases)) == sum(map(len, aliases)), "Overlapping gold groups")
    hits = sum(bool(chosen & group) for group in aliases)
    found = sum(bool(pool & group) for group in aliases)
    gold = len(aliases)
    out = dict(n_gold=gold, pool_hits=found, hits=hits, hit=int(hits > 0), full=int(hits == gold),
               recall=hits / gold, pool_full=int(found == gold),
               cutoff_loss=int(found == gold and hits < gold), missing_pool=gold-found,
               lost_in_selection=found-hits, chunks=len(chosen))
    if relevant is not None:
        require(chosen <= relevant.keys() and all(type(relevant[c]) is bool for c in chosen),
                "Incomplete relevance judgments")
        out["noise"] = mean(not relevant[c] for c in chosen)
    return out


def evidence_summary(rows):
    """Percentages. Micro recall uses support-weighted counts, macro weights questions equally."""
    require(rows, "No questions")
    result = {"n": len(rows), "gold": sum(x["n_gold"] for x in rows),
              "hits": sum(x["hits"] for x in rows)}
    result["recall_micro_pct"] = 100 * result["hits"] / result["gold"]
    for metric in ("hit", "recall", "full", "pool_full", "cutoff_loss"):
        key = "recall_macro" if metric == "recall" else metric
        result[key + "_pct"] = 100 * mean(r[metric] for r in rows)
    result["noise_pct"] = 100 * mean(r["noise"] for r in rows) if all("noise" in r for r in rows) else None
    return result


def support_change(one_round, two_rounds, groups):
    """Set difference on annotated passages after collapsing aliases."""
    def labels(ids):
        return {i for i, group in enumerate(groups) if set(ids).intersection(group)}
    a, b = labels(one_round), labels(two_rounds)
    return dict(added=len(b-a), lost=len(a-b), net=len(b)-len(a))


def classify_error(correct, coverage, accessible=None):
    if correct:
        return "correct"
    if coverage["full"]:
        return "QAE"
    if accessible is None:
        return "unresolved"
    require(type(accessible) is bool, "Expected gold accessibility as true, false or unknown")
    return "CE" if accessible else "RE"


def count_tokens(requests):
    """Per logical execution, including repeated inputs. Cache hits stay in prompt_tokens."""
    totals = Counter(prompt_tokens=0, completion_tokens=0, judge_tokens=0)
    seen = set()
    for r in requests:
        key = r["stage"], r["ordinal"]
        require(key not in seen, "Duplicate logical request")
        seen.add(key)
        p, c = r["prompt_tokens"], r["completion_tokens"]
        require(all(type(v) is int and v >= 0 for v in (p, c)) and p+c == r["total_tokens"],
                "Invalid token usage")
        if r["stage"] == "judge":
            totals["judge_tokens"] += p+c
        else:
            totals.update(prompt_tokens=p, completion_tokens=c)
            totals[r["stage"] + "_input"] += p
    require(totals["prompt_tokens"] > 0, "Missing online token usage")
    totals["online_tokens"] = totals["prompt_tokens"] + totals["completion_tokens"]
    return dict(totals)


def scope_summary(steps, cap=.45):
    """Measure each query separately. Do not pool entity or triple sets across questions."""
    require(steps and all(s["budget_unit"] == "sub_query" for s in steps), "Wrong budget unit")
    result = {"steps": len(steps), "over_cap_steps": 0}
    for f in SCOPE:
        values = [s[f] for s in steps]
        require(all(isfinite(v) and 0 <= v <= 1 for v in values), "Invalid scope")
        result[f + "_mean_pct"] = 100 * mean(values)
        result[f + "_max_pct"] = 100 * max(values)
    result["over_cap_steps"] = sum(any(s[f] > cap for f in SCOPE) for s in steps)
    for f in ("first_round_experts", "additional_experts"):
        result[f] = mean(len(set(s[f])) for s in steps)
    return result


def paired_accuracy(left, right, iterations=10000, seed=2990):
    """Accuracy of left minus right, in points, paired by id after reference and text checks."""
    def index(records):
        by_id = {r["question_id"]: r for r in records}
        require(len(by_id) == len(records) > 0, "Empty or duplicate questions")
        return by_id
    a, b = index(left), index(right)
    require(a.keys() == b.keys(), "Unmatched question IDs")
    deltas, outcomes = [], Counter()
    for q in sorted(a):
        require(all(a[q][k] == b[q][k] for k in ("question", "ground_truth")), "Reference mismatch")
        x, y = a[q]["correct"], b[q]["correct"]
        require(all(type(i) is int and i in (0, 1) for i in (x, y)), "Missing binary judgment")
        deltas.append(x-y)
        outcomes[x, y] += 1
    require(iterations > 0, "Empty bootstrap")
    rng = random.Random(seed)
    n = len(deltas)
    distribution = sorted(100 * sum(rng.choices(deltas, k=n)) / n for _ in range(iterations))

    def percentile(p):
        t = (iterations-1) * p
        i = floor(t)
        return distribution[i] + (t-i)*(distribution[min(i+1, iterations-1)]-distribution[i])

    return dict(n=n, both_correct=outcomes[1, 1], left_only=outcomes[1, 0], right_only=outcomes[0, 1],
                both_wrong=outcomes[0, 0], delta_pp=100 * mean(deltas), ci_low_pp=percentile(.025),
                ci_high_pp=percentile(.975), iterations=iterations, seed=seed)
