PREFER_GPU = True
MODEL_CANDIDATES = ["en_core_web_trf", "en_core_web_sm"]

WINDOW_SENTENCES = 2
MIN_MENTIONS = 2
SIMILARITY_THRESHOLD = 0.97
CONTEXT_SIMILARITY_THRESHOLD = 0.55

CHUNK_TARGET_CHARS = 200_000
NLP_MAX_LENGTH_SAFETY = 2_000_000
BATCH_SIZE = 4

ENABLE_COREF = True
COREF_CANDIDATES = [
    "coreferee",
    "experimental_coref",
]

ENABLE_DEPENDENCY_INTERACTIONS = True
ENABLE_DIALOGUE_INTERACTIONS = True
ENABLE_PARAGRAPH_EDGES = True
ENABLE_SCENE_EDGES = True

SCENE_BREAK_PARAGRAPHS = 3
SCENE_BREAK_BLANK_LINES = 2

EDGE_WEIGHTS = {
    "co_mention": 1.0,
    "same_paragraph": 1.75,
    "same_scene": 1.25,
    "dialogue": 3.5,
    "dependency": 4.0,
    "coref_linked_presence": 1.5,
}

SIGNAL_PRECISION = {
    "dependency": 0.9,
    "dialogue": 0.85,
    "coref_linked_presence": 0.7,
    "same_paragraph": 0.55,
    "co_mention": 0.45,
    "same_scene": 0.35,
}
