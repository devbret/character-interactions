import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def read_text_file(file_path: Path) -> str:
    if not file_path.is_file():
        logger.error(f"File not found: {file_path}")
        raise FileNotFoundError(f"File not found: {file_path}")
    try:
        text = file_path.read_text(encoding="utf-8")
        logger.info(f"Successfully read file: {file_path}")
        return text
    except Exception:
        logger.exception(f"Error reading file {file_path}")
        raise


def get_txt_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise NotADirectoryError(f"Input directory does not exist or is not a directory: {input_dir}")
    files = sorted([p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"])
    if not files:
        logger.warning(f"No .txt files found in {input_dir}")
    else:
        logger.info(f"Found {len(files)} .txt file(s) in {input_dir}")
    return files
