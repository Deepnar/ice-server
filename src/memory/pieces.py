"""Every exchange, cut into pieces of two or three sentences, each with its own vector.

The reranker reads an exchange's nearest pieces before it decides which exchanges are worth reading whole, which is
less than half the reading (retrieval_rerank_pieces). The words are never copied or rewritten: a piece is a place
(start, stop) in the exchange's own text.
"""
import re

import structlog
from sqlalchemy import exists

from src.api.config import settings
from src.memory.embedder import get_embedder
from src.memory.models import EpisodicMemory, EpisodicPiece

logger = structlog.get_logger("ice.memory.pieces")

_LETTERS_PER_TOKEN = 4.2
_SENTENCE = re.compile(r"[^\n]+?(?:[.!?:](?=\s)|(?=\n)|$)")


def cut(text, tokens=None):
    """[(start, stop)] of the pieces: whole sentences or lines together until about `tokens`; a longer one is split."""
    room = int((tokens or settings.piece_tokens) * _LETTERS_PER_TOKEN)
    pieces, start, stop = [], None, None
    for found in _SENTENCE.finditer(text or ""):
        if not found.group().strip():
            continue
        for a in range(found.start(), found.end(), int(room * 2.5)):
            b = min(found.end(), a + int(room * 2.5))
            if start is not None and b - start > room:
                pieces.append((start, stop))
                start = None
            start, stop = (a if start is None else start), b
    if start is not None:
        pieces.append((start, stop))
    return pieces


def write_pieces(db, turns, embedder=None):
    """Store the pieces of these exchanges; one that has them is left alone. Returns how many pieces were written."""
    have = {t for (t,) in db.query(EpisodicPiece.turn_id).filter(EpisodicPiece.turn_id.in_([t.id for t in turns])).distinct()}
    places = [(t, n, a, b) for t in turns if t.id not in have for n, (a, b) in enumerate(cut(t.raw_text))]
    if not places:
        return 0
    vectors = (embedder or get_embedder()).encode([t.raw_text[a:b].strip() for t, _, a, b in places], batch_size=64,
                                                  convert_to_tensor=False, show_progress_bar=False)
    db.add_all(EpisodicPiece(turn_id=t.id, piece=n, start=a, stop=b, embedding=list(map(float, v)))
               for (t, n, a, b), v in zip(places, vectors, strict=True))
    db.commit()
    logger.info("pieces_written", exchanges=len(turns) - len(have), pieces=len(places))
    return len(places)


def run_pending_pieces(db, limit=None, embedder=None):
    """The background job: exchanges saved before pieces existed, or whose own write failed. Newest first."""
    turns = (db.query(EpisodicMemory).filter(EpisodicMemory.raw_text != "", ~exists().where(EpisodicPiece.turn_id == EpisodicMemory.id))
             .order_by(EpisodicMemory.timestamp.desc()).limit(limit or settings.pieces_exchanges_per_run).all())
    return sum(write_pieces(db, turns[i:i + 20], embedder) for i in range(0, len(turns), 20))
