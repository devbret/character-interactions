from analyzer.lexicon import BAD_PERSONS, HONORIFICS


def strip_possessive(name: str) -> str:
    return name.rstrip().removesuffix("'s").removesuffix("\u2019s").strip()


def normalize_tokens(tokens: list[str]) -> list[str]:
    out = []
    for t in tokens:
        t0 = "".join([ch for ch in t if ch.isalpha() or ch in "-\u2019'"])
        t0 = t0.strip("'\u2019").lower()
        if not t0:
            continue
        if t0 in HONORIFICS:
            continue
        out.append(t0)
    return out


def normalize_name(raw: str) -> str:
    raw = strip_possessive(raw)
    toks = normalize_tokens(raw.split())
    return " ".join(t.title() for t in toks)


def is_likely_valid_person_name(name: str) -> bool:
    if not name:
        return False
    if name in BAD_PERSONS:
        return False
    if len(name) < 2:
        return False
    parts = name.split()
    if len(parts) == 1:
        p = parts[0]
        if len(p) < 3:
            return False
    return not any(ch.isdigit() for ch in name)
