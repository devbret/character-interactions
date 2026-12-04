import re

from analyzer import config


def chunk_text(text: str, target_chars: int = config.CHUNK_TARGET_CHARS) -> list[str]:
    paras = text.split("\n\n")
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush():
        nonlocal buf, buf_len
        if buf:
            chunks.append("\n\n".join(buf))
            buf = []
            buf_len = 0

    for p in paras:
        plen = len(p)
        if plen > target_chars:
            flush()
            start = 0
            while start < plen:
                end = min(start + target_chars, plen)
                chunks.append(p[start:end])
                start = end
            continue

        if buf_len + plen + (2 if buf else 0) <= target_chars:
            buf.append(p)
            buf_len += plen + (2 if buf else 0)
        else:
            flush()
            buf.append(p)
            buf_len = plen

    flush()
    return chunks


def compute_paragraph_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []
    for m in re.finditer(r"(.*?)(?:\n\s*\n|$)", text, flags=re.DOTALL):
        s, e = m.span(1)
        if s == e:
            continue
        spans.append((s, e))
    return spans


def compute_scene_map(text: str, para_spans: list[tuple[int, int]]) -> dict[int, int]:
    scene_map: dict[int, int] = {}
    current_scene = 0
    last_para_end = None
    consecutive_short_breaks = 0

    for para_idx, (start, end) in enumerate(para_spans):
        if last_para_end is not None:
            gap = text[last_para_end:start]
            blank_groups = gap.count("\n\n")
            if blank_groups >= config.SCENE_BREAK_BLANK_LINES:
                current_scene += 1
                consecutive_short_breaks = 0
            else:
                consecutive_short_breaks += 1
                if consecutive_short_breaks >= config.SCENE_BREAK_PARAGRAPHS:
                    current_scene += 1
                    consecutive_short_breaks = 0
        scene_map[para_idx] = current_scene
        last_para_end = end

    return scene_map


def compute_chunk_layout(
    text: str,
    para_spans: list[tuple[int, int]],
    chunks: list[str],
) -> tuple[list[list[tuple[int, int]]], list[list[int]]]:
    chunk_para_slices: list[list[tuple[int, int]]] = []
    chunk_para_indices: list[list[int]] = []
    current_char = 0
    para_cursor = 0

    for chunk in chunks:
        chunk_start = text.find(chunk, current_char)
        if chunk_start < 0:
            chunk_start = current_char
        chunk_end = chunk_start + len(chunk)
        current_char = chunk_end

        local_spans: list[tuple[int, int]] = []
        local_indices: list[int] = []
        while para_cursor < len(para_spans):
            pstart, pend = para_spans[para_cursor]
            if pstart >= chunk_end:
                break
            if pend <= chunk_start:
                para_cursor += 1
                continue
            local_spans.append((max(0, pstart - chunk_start), min(len(chunk), pend - chunk_start)))
            local_indices.append(para_cursor)
            if pend > chunk_end:
                break
            para_cursor += 1
        chunk_para_slices.append(local_spans)
        chunk_para_indices.append(local_indices)

    return chunk_para_slices, chunk_para_indices


def sent_index_of_token(tok_i: int, sent_starts: list[int]) -> int:
    lo, hi = 0, len(sent_starts) - 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if sent_starts[mid] <= tok_i:
            lo = mid + 1
        else:
            hi = mid - 1
    return hi


def paragraph_index_of_char(span_start_char: int, para_spans: list[tuple[int, int]]) -> int:
    for i, (start, end) in enumerate(para_spans):
        if start <= span_start_char < end:
            return i
    return max(0, len(para_spans) - 1)


def scene_index_of_paragraph(para_idx: int, scene_map: dict[int, int]) -> int:
    return scene_map.get(para_idx, 0)
