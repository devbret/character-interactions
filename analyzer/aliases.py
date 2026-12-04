import difflib
from collections import defaultdict

from analyzer import config
from analyzer.lexicon import NICKNAMES


def nickname_normalized_parts(name: str) -> list[str]:
    return [NICKNAMES.get(p.lower(), p.lower()) for p in name.split()]


def jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def build_name_contexts(mentions: list[dict]) -> dict[str, set[str]]:
    contexts: dict[str, set[str]] = defaultdict(set)
    by_paragraph: dict[int, set[str]] = defaultdict(set)

    for m in mentions:
        by_paragraph[m["paragraph"]].add(m["name"])

    for names in by_paragraph.values():
        for n in names:
            contexts[n].update(x for x in names if x != n)

    return contexts


def should_merge_name_pair(a: str, b: str, name_contexts: dict[str, set[str]]) -> bool:
    if a == b:
        return True

    a_nick = nickname_normalized_parts(a)
    b_nick = nickname_normalized_parts(b)
    if not a_nick or not b_nick:
        return False
    a_first_n = a_nick[0]
    b_first_n = b_nick[0]
    a_last = a_nick[-1]
    b_last = b_nick[-1]

    if len(a_nick) == 1 and a_nick[0] in b_nick:
        return True
    if len(b_nick) == 1 and b_nick[0] in a_nick:
        return True

    if a_last == b_last and a_first_n == b_first_n:
        return True

    if (
        a_first_n == b_first_n
        and len(a_nick) != len(b_nick)
        and jaccard_similarity(name_contexts.get(a, set()), name_contexts.get(b, set())) >= config.CONTEXT_SIMILARITY_THRESHOLD
    ):
        return True

    ratio = difflib.SequenceMatcher(None, " ".join(a_nick), " ".join(b_nick)).ratio()
    if ratio >= config.SIMILARITY_THRESHOLD:
        if a_last == b_last or set(a_nick) <= set(b_nick) or set(b_nick) <= set(a_nick):
            return True
        if a_first_n == b_first_n and jaccard_similarity(name_contexts.get(a, set()), name_contexts.get(b, set())) >= config.CONTEXT_SIMILARITY_THRESHOLD:
            return True

    return False


def choose_canonical_name(a: str, b: str, mention_counts: dict[str, int]) -> str:
    ca = mention_counts.get(a, 0)
    cb = mention_counts.get(b, 0)
    a_words = len(a.split())
    b_words = len(b.split())

    if a_words != b_words:
        fuller, shorter = (a, b) if a_words > b_words else (b, a)
        c_fuller = mention_counts.get(fuller, 0)
        c_shorter = mention_counts.get(shorter, 0)
        if c_fuller >= max(config.MIN_MENTIONS, 0.1 * c_shorter):
            return fuller
        return shorter

    if ca != cb:
        return a if ca > cb else b
    if len(a) != len(b):
        return a if len(a) > len(b) else b
    return min(a, b)


def build_alias_map(mention_counts: dict[str, int], name_contexts: dict[str, set[str]]) -> dict[str, str]:
    names = sorted(mention_counts.keys(), key=lambda n: (-mention_counts[n], -len(n), n))
    parent = {n: n for n in names}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: str, b: str):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        canonical = choose_canonical_name(ra, rb, mention_counts)
        other = rb if canonical == ra else ra
        parent[other] = canonical

    buckets: dict[str, list[str]] = defaultdict(list)
    for name in names:
        for part in set(nickname_normalized_parts(name)):
            buckets[part].append(name)

    compared: set[tuple[str, str]] = set()
    for bucket in buckets.values():
        for i, name in enumerate(bucket):
            for other in bucket[i + 1:]:
                pair = (name, other) if name < other else (other, name)
                if pair in compared:
                    continue
                compared.add(pair)
                if should_merge_name_pair(name, other, name_contexts):
                    union(name, other)

    alias_to_canon = {n: find(n) for n in names}
    return alias_to_canon
