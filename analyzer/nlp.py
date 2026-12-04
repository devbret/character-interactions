import importlib
import logging

import spacy

from analyzer import config

logger = logging.getLogger(__name__)

_nlp = None


def load_nlp():
    if config.PREFER_GPU:
        try:
            spacy.require_gpu()
            logger.info("Using GPU for spaCy.")
        except Exception:
            logger.info("GPU not available; using CPU.")

    last_err = None
    for name in config.MODEL_CANDIDATES:
        try:
            nlp = spacy.load(name)

            if not config.ENABLE_DEPENDENCY_INTERACTIONS and "parser" in nlp.pipe_names:
                nlp.disable_pipes("parser")
                logger.info("Disabled parser to reduce memory usage.")

            if "senter" not in nlp.pipe_names and "sentencizer" not in nlp.pipe_names:
                nlp.add_pipe("sentencizer")
                logger.info("Added sentencizer.")

            if config.ENABLE_COREF:
                maybe_add_coref(nlp)

            nlp.max_length = max(nlp.max_length, config.NLP_MAX_LENGTH_SAFETY)
            logger.info(f"Loaded spaCy model: {name}")
            logger.info(f"Active pipes: {nlp.pipe_names}")
            return nlp
        except Exception as e:
            last_err = e
            logger.warning(f"Could not load {name}: {e}")
    raise RuntimeError(f"No suitable spaCy model found. Last error: {last_err}")


def maybe_add_coref(nlp):
    for coref_name in config.COREF_CANDIDATES:
        try:
            if coref_name == "coreferee":
                importlib.import_module("coreferee")
                if "coreferee" not in nlp.pipe_names:
                    nlp.add_pipe("coreferee")
                    logger.info("Enabled coreferee coreference resolution.")
                return
            elif coref_name not in nlp.pipe_names:
                nlp.add_pipe(coref_name)
                logger.info(f"Enabled optional coreference component: {coref_name}")
                return
        except Exception as e:
            logger.info(f"Coreference component {coref_name} unavailable: {e}")
    logger.info("No coreference component enabled; proceeding without coreference.")


def get_nlp():
    global _nlp
    if _nlp is None:
        _nlp = load_nlp()
    return _nlp
