import json
import logging
from collections import Counter, defaultdict
from pathlib import Path

from analyzer import config
from analyzer.aliases import build_alias_map, build_name_contexts
from analyzer.files import get_txt_files, read_text_file
from analyzer.interactions import (
    add_pair_weight,
    build_interaction_evidence,
    collect_dependency_raw_pairs,
    collect_dialogue_sentence_names,
    edge_confidence,
)
from analyzer.mentions import extract_person_mentions, get_coref_mentions
from analyzer.nlp import get_nlp
from analyzer.segmentation import chunk_text, compute_chunk_layout, compute_paragraph_spans, compute_scene_map

logger = logging.getLogger(__name__)


def analyze_corpus(input_dir: Path, output_file: Path) -> None:
    logger.info("Starting corpus analysis...")

    txt_files = get_txt_files(input_dir)
    if not txt_files:
        return

    all_mentions: list[dict] = []
    mention_counts: dict[str, int] = {}
    dialogue_sentence_sets: Counter = Counter()
    dependency_raw_pairs: Counter = Counter()
    global_sent_offset = 0
    global_para_offset = 0
    global_scene_offset = 0

    for p in txt_files:
        text = read_text_file(p)
        para_spans = compute_paragraph_spans(text)
        scene_map = compute_scene_map(text, para_spans)
        chunks = chunk_text(text, config.CHUNK_TARGET_CHARS)
        logger.info(f"{p.name}: split into {len(chunks)} chunk(s).")
        chunk_para_slices, chunk_para_indices = compute_chunk_layout(text, para_spans, chunks)

        docs = get_nlp().pipe(chunks, batch_size=config.BATCH_SIZE)
        for doc, local_para_spans, local_indices in zip(docs, chunk_para_slices, chunk_para_indices):
            para_index_map = [global_para_offset + g for g in local_indices]
            local_scene_map = {
                i: global_scene_offset + scene_map.get(g, 0) for i, g in enumerate(local_indices)
            }

            mentions = extract_person_mentions(doc, local_para_spans, local_scene_map)
            coref_mentions = get_coref_mentions(doc, mentions, local_para_spans, local_scene_map)

            for m in mentions + coref_mentions:
                m["sentence_global"] = m["sentence"] + global_sent_offset
                m["paragraph_global"] = (
                    para_index_map[m["paragraph"]] if m["paragraph"] < len(para_index_map) else global_para_offset
                )
                m["scene_global"] = m["scene"]
                all_mentions.append(m)

                if not m["is_coref"]:
                    mention_counts[m["name"]] = mention_counts.get(m["name"], 0) + 1

            dialogue_sentence_sets.update(collect_dialogue_sentence_names(doc))
            dependency_raw_pairs.update(collect_dependency_raw_pairs(doc))

            global_sent_offset += sum(1 for _ in doc.sents)

        global_para_offset += len(para_spans)
        global_scene_offset += (max(scene_map.values()) + 1) if scene_map else 1

    if not all_mentions:
        logger.warning("No PERSON entities found in the corpus.")
        return

    mention_counts = {
        k: v for k, v in mention_counts.items()
        if v >= config.MIN_MENTIONS or (len(k.split()) > 1 and v >= 1)
    }
    if not mention_counts:
        logger.warning(f"All names filtered out by MIN_MENTIONS={config.MIN_MENTIONS}. Lower the threshold?")
        return

    base_mentions_for_context = [m for m in all_mentions if m["name"] in mention_counts]
    name_contexts = build_name_contexts(base_mentions_for_context)
    alias_to_canon = build_alias_map(mention_counts, name_contexts)
    canonicals = sorted({alias_to_canon[a] for a in mention_counts})
    logger.info(f"Merged to {len(canonicals)} canonical character(s).")

    aliases: dict[str, list[str]] = defaultdict(list)
    for name, canon in alias_to_canon.items():
        if name != canon:
            aliases[canon].append(name)
    for names in aliases.values():
        names.sort()

    sentence_mentions: dict[int, set[str]] = {}
    paragraph_mentions: dict[int, set[str]] = {}
    scene_mentions: dict[int, set[str]] = {}

    node_mentions = Counter()
    node_named_mentions = Counter()
    node_coref_mentions = Counter()
    node_paragraphs: dict[str, set[int]] = defaultdict(set)
    node_scenes: dict[str, set[int]] = defaultdict(set)

    for m in all_mentions:
        raw = m["name"]
        if raw not in mention_counts:
            continue
        canon = alias_to_canon.get(raw, raw)

        sentence_mentions.setdefault(m["sentence_global"], set()).add(canon)
        paragraph_mentions.setdefault(m["paragraph_global"], set()).add(canon)
        scene_mentions.setdefault(m["scene_global"], set()).add(canon)

        node_mentions[canon] += 1
        if m["is_coref"]:
            node_coref_mentions[canon] += 1
        else:
            node_named_mentions[canon] += 1
        node_paragraphs[canon].add(m["paragraph_global"])
        node_scenes[canon].add(m["scene_global"])

    edge_evidence = build_interaction_evidence(sentence_mentions, paragraph_mentions, scene_mentions)

    for names, count in dialogue_sentence_sets.items():
        canon = sorted({alias_to_canon[nm] for nm in names if nm in alias_to_canon})
        for i in range(len(canon)):
            for j in range(i + 1, len(canon)):
                add_pair_weight(edge_evidence, canon[i], canon[j], "dialogue", count)

    for (subj_raw, obj_raw), count in dependency_raw_pairs.items():
        subj = {alias_to_canon[nm] for nm in subj_raw if nm in alias_to_canon}
        obj = {alias_to_canon[nm] for nm in obj_raw if nm in alias_to_canon}
        for a in subj:
            for b in obj:
                if a != b:
                    add_pair_weight(edge_evidence, a, b, "dependency", count)

    for m in all_mentions:
        if not m["is_coref"]:
            continue
        canon = alias_to_canon.get(m["name"], m["name"])
        chars = sentence_mentions.get(m["sentence_global"], set())
        for other in chars:
            if other != canon:
                add_pair_weight(edge_evidence, canon, other, "coref_linked_presence", 1)

    edge_scores: dict[tuple[str, str], int] = {}
    for pair, evidence in edge_evidence.items():
        score = 0.0
        for key, amount in evidence.items():
            score += config.EDGE_WEIGHTS.get(key, 1.0) * amount
        edge_scores[pair] = max(1, round(score))

    nodes = []
    neighbor_map: dict[str, set[str]] = defaultdict(set)
    for (a, b), score in edge_scores.items():
        if score > 0:
            neighbor_map[a].add(b)
            neighbor_map[b].add(a)

    edges = []
    for (a, b), score in sorted(edge_scores.items(), key=lambda kv: (-kv[1], kv[0][0], kv[0][1])):
        evidence = edge_evidence[(a, b)]
        edges.append({
            "source": a,
            "target": b,
            "weight": score,
            "confidence": edge_confidence(evidence),
            "evidence": dict(evidence),
        })

    weighted_degree = Counter()
    for (a, b), score in edge_scores.items():
        weighted_degree[a] += score
        weighted_degree[b] += score

    for c in canonicals:
        nodes.append({
            "id": c,
            "mentions": node_mentions[c],
            "named_mentions": node_named_mentions[c],
            "coref_mentions": node_coref_mentions[c],
            "paragraphs": len(node_paragraphs[c]),
            "scenes": len(node_scenes[c]),
            "unique_neighbors": len(neighbor_map[c]),
            "weighted_degree": weighted_degree[c],
        })

    pipes = get_nlp().pipe_names
    data = {
        "characters": canonicals,
        "aliases": {c: aliases.get(c, []) for c in canonicals},

        "nodes": nodes,
        "edges": edges,

        "settings": {
            "window_sentences": config.WINDOW_SENTENCES,
            "min_mentions": config.MIN_MENTIONS,
            "similarity_threshold": config.SIMILARITY_THRESHOLD,
            "context_similarity_threshold": config.CONTEXT_SIMILARITY_THRESHOLD,
            "edge_weights": config.EDGE_WEIGHTS,
            "coref_enabled": config.ENABLE_COREF,
            "dependency_enabled": config.ENABLE_DEPENDENCY_INTERACTIONS and ("parser" in pipes),
            "dialogue_enabled": config.ENABLE_DIALOGUE_INTERACTIONS,
            "paragraph_edges_enabled": config.ENABLE_PARAGRAPH_EDGES,
            "scene_edges_enabled": config.ENABLE_SCENE_EDGES,
            "spacy_model_pipes": pipes,
        },
    }

    try:
        output_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info(f"Interaction data successfully written to {output_file}")
    except Exception:
        logger.exception(f"Error writing JSON file {output_file}")
        raise
