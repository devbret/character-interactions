import argparse
import logging
from pathlib import Path

from analyzer import config
from analyzer.corpus import analyze_corpus

logger = logging.getLogger(__name__)


def setup_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[
            logging.FileHandler("character_analysis.log", mode="w"),
            logging.StreamHandler(),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyze character interactions in .txt files and write a JSON network for the D3 frontend."
    )
    parser.add_argument("--input", type=Path, default=Path("input"),
                        help="Directory containing .txt files to analyze (default: input)")
    parser.add_argument("--output", type=Path, default=Path("character_interactions.json"),
                        help="Path of the JSON file to write (default: character_interactions.json)")
    parser.add_argument("--min-mentions", type=int, default=config.MIN_MENTIONS,
                        help=f"Minimum mentions for a single-word name to be kept (default: {config.MIN_MENTIONS})")
    args = parser.parse_args()

    config.MIN_MENTIONS = args.min_mentions
    setup_logging()

    try:
        analyze_corpus(args.input, args.output)
        logger.info("Process completed.")
    except Exception as e:
        logger.error(f"Failed to analyze corpus: {e}")
        raise


if __name__ == "__main__":
    main()
