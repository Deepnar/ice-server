"""C12 D10: text extraction behind a swappable ENGINE.

Open WebUI does not OCR in-process either — it exposes a content-extraction
engine setting whose non-default options (Apache Tika, Docling) run as their
own Docker containers and do the OCR there (Tika's image bundles Tesseract;
Docling exposes do_ocr / ocr_engine / ocr_lang). ICE copies that shape for the
same reason: Track F's end state is one installer, and a `tesseract` system
binary in setup.sh fights it.

So this module is the seam and nothing more. `builtin` (the default) is the
parser set in `parsers.py`: it takes embedded text as it is, and since
2026-12-24 a model on this computer reads scanned pages, pictures, sound and
video. Another engine would be a new branch here plus a compose service.
"""

import structlog

from src.api.config import settings
from src.ingestion.documents import parsers

logger = structlog.get_logger("ice.ingestion.documents.extract")

ENGINES = ("builtin", "tika", "docling")

_DEFERRED = (
    "the '{engine}' extraction engine is not implemented. Use 'builtin': it reads scans too.")


def current_engine() -> str:
    engine = getattr(settings, "document_extraction_engine", "builtin")
    if engine not in ENGINES:
        logger.warning("unknown_extraction_engine", engine=engine,
                       falling_back_to="builtin")
        return "builtin"
    return engine


def extract(path: str, file_type: str = None, reading: parsers.Reading = None) -> parsers.DocumentParse:
    """File → DocumentParse via the configured engine. *reading*: also what only a model can read, which takes a while."""
    engine = current_engine()
    if engine != "builtin":
        raise NotImplementedError(_DEFERRED.format(engine=engine))
    return parsers.parse_file(path, file_type, reading)
