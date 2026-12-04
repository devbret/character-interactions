import logging

from analyzer import config
from analyzer.lexicon import PRONOUNS
from analyzer.names import is_likely_valid_person_name, normalize_name
from analyzer.segmentation import paragraph_index_of_char, scene_index_of_paragraph, sent_index_of_token

logger = logging.getLogger(__name__)


def extract_person_mentions(doc, para_spans: list[tuple[int, int]], scene_map: dict[int, int]) -> list[dict]:
    mentions = []
    sent_starts = [s.start for s in doc.sents]

    for ent in doc.ents:
        if ent.label_ != "PERSON":
            continue
        norm = normalize_name(ent.text)
        if not norm or not is_likely_valid_person_name(norm):
            continue

        sidx = sent_index_of_token(ent.start, sent_starts)
        pidx = paragraph_index_of_char(ent.start_char, para_spans)
        scene_idx = scene_index_of_paragraph(pidx, scene_map)
        mentions.append({
            "sentence": sidx,
            "paragraph": pidx,
            "scene": scene_idx,
            "name": norm,
            "raw": ent.text,
            "start": ent.start,
            "end": ent.end,
            "start_char": ent.start_char,
            "end_char": ent.end_char,
            "is_coref": False,
        })
    return mentions


def build_local_entity_lookup(mentions: list[dict]) -> dict[tuple[int, int], str]:
    lookup = {}
    for m in mentions:
        lookup[(m["start"], m["end"])] = m["name"]
    return lookup


def get_coref_mentions(doc, mentions: list[dict], para_spans: list[tuple[int, int]], scene_map: dict[int, int]) -> list[dict]:
    if not config.ENABLE_COREF:
        return []

    coref_mentions: list[dict] = []
    sent_starts = [s.start for s in doc.sents]
    entity_lookup = build_local_entity_lookup(mentions)

    try:
        if hasattr(doc._, "coref_chains") and doc._.coref_chains:
            for chain in doc._.coref_chains:
                canonical_name = None
                for mention in chain:
                    try:
                        span = doc[mention[0]:mention[-1] + 1]
                    except Exception:
                        continue
                    key = (span.start, span.end)
                    if key in entity_lookup:
                        canonical_name = entity_lookup[key]
                        break

                if not canonical_name:
                    continue

                for mention in chain:
                    try:
                        span = doc[mention[0]:mention[-1] + 1]
                    except Exception:
                        continue
                    txt = span.text.strip()
                    if txt.lower() not in PRONOUNS:
                        continue

                    sidx = sent_index_of_token(span.start, sent_starts)
                    pidx = paragraph_index_of_char(span.start_char, para_spans)
                    scene_idx = scene_index_of_paragraph(pidx, scene_map)
                    coref_mentions.append({
                        "sentence": sidx,
                        "paragraph": pidx,
                        "scene": scene_idx,
                        "name": canonical_name,
                        "raw": txt,
                        "start": span.start,
                        "end": span.end,
                        "start_char": span.start_char,
                        "end_char": span.end_char,
                        "is_coref": True,
                    })
            return coref_mentions
    except Exception as e:
        logger.info(f"coreferee-style extraction skipped: {e}")

    return coref_mentions
