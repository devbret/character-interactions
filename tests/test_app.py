from collections import Counter

from analyzer.aliases import build_alias_map, choose_canonical_name, jaccard_similarity, should_merge_name_pair
from analyzer.interactions import edge_confidence
from analyzer.names import is_likely_valid_person_name, normalize_name, strip_possessive
from analyzer.segmentation import chunk_text, compute_chunk_layout, compute_paragraph_spans, compute_scene_map


def test_normalize_name_strips_honorifics_and_possessives():
    assert normalize_name("Mr. Darcy's") == "Darcy"
    assert normalize_name("Lady Catherine") == "Catherine"


def test_normalize_name_keeps_surface_form_of_nicknames():
    assert normalize_name("Bob Sutton") == "Bob Sutton"
    assert normalize_name("Liz") == "Liz"


def test_normalize_name_title_cases():
    assert normalize_name("elizabeth bennet") == "Elizabeth Bennet"


def test_is_likely_valid_person_name():
    assert is_likely_valid_person_name("Alice")
    assert not is_likely_valid_person_name("")
    assert not is_likely_valid_person_name("Monday")
    assert not is_likely_valid_person_name("Al")
    assert not is_likely_valid_person_name("R2D2")


def test_strip_possessive():
    assert strip_possessive("Alice's") == "Alice"
    assert strip_possessive("Alice\u2019s") == "Alice"
    assert strip_possessive("Alice") == "Alice"


def test_chunk_text_within_target_preserves_content():
    paras = ["a" * 80, "b" * 80, "c" * 80]
    text = "\n\n".join(paras)
    chunks = chunk_text(text, target_chars=100)
    assert all(len(c) <= 100 for c in chunks)
    assert "\n\n".join(chunks) == text


def test_chunk_text_splits_oversized_paragraph():
    text = "y" * 250
    chunks = chunk_text(text, target_chars=100)
    assert "".join(chunks) == text
    assert max(len(c) for c in chunks) <= 100


def test_compute_paragraph_spans():
    text = "First para.\n\nSecond para.\n\nThird."
    spans = compute_paragraph_spans(text)
    assert [text[s:e] for s, e in spans] == ["First para.", "Second para.", "Third."]


def test_compute_scene_map_blank_line_break():
    text = "A.\n\n\n\nB."
    spans = compute_paragraph_spans(text)
    scene_map = compute_scene_map(text, spans)
    assert scene_map[0] == 0
    assert scene_map[1] == 1


def test_compute_scene_map_paragraph_count_break():
    text = "\n\n".join(f"Paragraph {i}." for i in range(5))
    spans = compute_paragraph_spans(text)
    scene_map = compute_scene_map(text, spans)
    assert [scene_map[i] for i in range(5)] == [0, 0, 0, 1, 1]


def test_compute_chunk_layout_straddling_paragraph():
    text = "aaaa\n\n" + "b" * 300
    chunks = chunk_text(text, target_chars=100)
    spans = compute_paragraph_spans(text)
    slices, indices = compute_chunk_layout(text, spans, chunks)
    assert indices == [[0], [1], [1], [1]]
    assert all(len(s) == len(i) for s, i in zip(slices, indices))


def test_should_merge_nickname_with_full_name():
    assert should_merge_name_pair("Bob", "Robert Sutton", {})


def test_should_merge_subname():
    assert should_merge_name_pair("Alice", "Alice Harper", {})


def test_should_not_merge_distinct_names():
    assert not should_merge_name_pair("Alice Harper", "Diana Cole", {})
    assert not should_merge_name_pair("Alice", "Diana", {})


def test_choose_canonical_prefers_fuller_frequent_name():
    counts = {"Alice": 30, "Alice Harper": 5}
    assert choose_canonical_name("Alice", "Alice Harper", counts) == "Alice Harper"


def test_choose_canonical_rejects_rare_fuller_name():
    counts = {"Alice": 30, "Alice Harper": 1}
    assert choose_canonical_name("Alice", "Alice Harper", counts) == "Alice"


def test_build_alias_map_merges_cluster():
    counts = {"Bob": 10, "Robert Sutton": 4, "Diana": 6}
    alias_map = build_alias_map(counts, {})
    assert alias_map["Bob"] == "Robert Sutton"
    assert alias_map["Robert Sutton"] == "Robert Sutton"
    assert alias_map["Diana"] == "Diana"


def test_edge_confidence_reflects_signal_precision():
    weak = edge_confidence(Counter({"same_scene": 1}))
    medium = edge_confidence(Counter({"co_mention": 2, "same_paragraph": 1}))
    strong = edge_confidence(Counter({"dialogue": 2, "dependency": 1}))
    assert 0 < weak < medium < strong < 1.0
    assert edge_confidence(Counter({"co_mention": 3})) == 0.45
    assert edge_confidence(Counter({"dependency": 0})) == 0.0


def test_jaccard_similarity():
    assert jaccard_similarity({"a", "b"}, {"b", "c"}) == 1 / 3
    assert jaccard_similarity(set(), {"a"}) == 0.0
