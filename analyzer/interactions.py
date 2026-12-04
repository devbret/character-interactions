from collections import Counter, defaultdict

from analyzer import config
from analyzer.lexicon import RELATION_VERBS
from analyzer.names import normalize_name
from analyzer.nlp import get_nlp


def add_pair_weight(edge_evidence: dict[tuple[str, str], Counter], a: str, b: str, key: str, amount: int = 1) -> None:
    if a == b:
        return
    pair = tuple(sorted((a, b)))
    edge_evidence[pair][key] += amount


def edge_confidence(evidence: Counter) -> float:
    miss = 1.0
    for key, amount in evidence.items():
        if amount > 0:
            miss *= 1.0 - config.SIGNAL_PRECISION.get(key, 0.4)
    return round(1.0 - miss, 3)


def build_interaction_evidence(
    sentence_mentions: dict[int, set[str]],
    paragraph_mentions: dict[int, set[str]],
    scene_mentions: dict[int, set[str]],
) -> dict[tuple[str, str], Counter]:
    edge_evidence: dict[tuple[str, str], Counter] = defaultdict(Counter)

    sidxs = sorted(sentence_mentions.keys())
    for idx, start in enumerate(sidxs):
        window_end = start + config.WINDOW_SENTENCES - 1
        window_chars: set[str] = set()
        k = idx
        while k < len(sidxs) and sidxs[k] <= window_end:
            window_chars.update(sentence_mentions[sidxs[k]])
            k += 1
        if len(window_chars) < 2:
            continue
        wc = sorted(window_chars)
        for i in range(len(wc)):
            for j in range(i + 1, len(wc)):
                add_pair_weight(edge_evidence, wc[i], wc[j], "co_mention", 1)

    if config.ENABLE_PARAGRAPH_EDGES:
        for chars in paragraph_mentions.values():
            if len(chars) < 2:
                continue
            wc = sorted(chars)
            for i in range(len(wc)):
                for j in range(i + 1, len(wc)):
                    add_pair_weight(edge_evidence, wc[i], wc[j], "same_paragraph", 1)

    if config.ENABLE_SCENE_EDGES:
        for chars in scene_mentions.values():
            if len(chars) < 2:
                continue
            wc = sorted(chars)
            for i in range(len(wc)):
                for j in range(i + 1, len(wc)):
                    add_pair_weight(edge_evidence, wc[i], wc[j], "same_scene", 1)

    return edge_evidence


def collect_dialogue_sentence_names(doc) -> Counter:
    sentence_name_sets = Counter()
    if not config.ENABLE_DIALOGUE_INTERACTIONS:
        return sentence_name_sets

    for sent in doc.sents:
        sent_text = sent.text
        if '"' not in sent_text and "\u201c" not in sent_text and "\u201d" not in sent_text:
            continue

        names = set()
        for ent in sent.ents:
            if ent.label_ == "PERSON":
                nm = normalize_name(ent.text)
                if nm:
                    names.add(nm)

        if len(names) >= 2:
            sentence_name_sets[tuple(sorted(names))] += 1

    return sentence_name_sets


def collect_dependency_raw_pairs(doc) -> Counter:
    raw_pairs = Counter()
    if not config.ENABLE_DEPENDENCY_INTERACTIONS or "parser" not in get_nlp().pipe_names:
        return raw_pairs

    token_name_map: dict[int, str] = {}
    for ent in doc.ents:
        if ent.label_ != "PERSON":
            continue
        nm = normalize_name(ent.text)
        if not nm:
            continue
        for tok in ent:
            token_name_map[tok.i] = nm

    for sent in doc.sents:
        for tok in sent:
            lemma = tok.lemma_.lower()
            if lemma not in RELATION_VERBS:
                continue

            subj_names = set()
            obj_names = set()

            for child in tok.children:
                dep = child.dep_.lower()
                if dep in {"nsubj", "nsubjpass", "csubj"}:
                    subj_names.update(collect_person_names_from_subtree(child, token_name_map))
                elif dep in {"dobj", "pobj", "iobj", "dative", "obj", "attr", "oprd"}:
                    obj_names.update(collect_person_names_from_subtree(child, token_name_map))
                elif dep == "prep":
                    for gc in child.children:
                        if gc.dep_.lower() == "pobj":
                            obj_names.update(collect_person_names_from_subtree(gc, token_name_map))

            if subj_names and obj_names:
                raw_pairs[(tuple(sorted(subj_names)), tuple(sorted(obj_names)))] += 1

    return raw_pairs


def collect_person_names_from_subtree(tok, token_name_map: dict[int, str]) -> set[str]:
    found = set()
    for t in tok.subtree:
        if t.i in token_name_map:
            found.add(token_name_map[t.i])
    return found
