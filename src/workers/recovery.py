"""After a restart: exchanges that were stored but never processed, and an import that was cut off.

The queue of exchanges waiting for their facts and summary lives in memory. A restart (an update, a power cut) empties it, and the store is
then the only place that knows: a stored exchange nobody has evaluated has no `lossless_flag`. Running one twice is harmless, every
stage keeps its own key.
"""
import structlog

from src.memory.models import Conversation, EpisodicMemory, ImportRun
from src.memory.source import source_units

logger = structlog.get_logger("ice.workers.recovery")
AT_ONCE = 500


def requeue_unprocessed(db_factory, runtime) -> int:
    db = db_factory()
    try:
        rows = (db.query(EpisodicMemory).join(Conversation, Conversation.id == EpisodicMemory.conversation_id)
                .filter(EpisodicMemory.lossless_flag.is_(None), EpisodicMemory.is_private.is_(False), Conversation.kind == "chat")
                .order_by(EpisodicMemory.timestamp.desc()).limit(AT_ONCE).all())       # the newest: an import's old ones wait for its own job
        for (import_id,) in db.query(ImportRun.id).filter(ImportRun.status == "running"):
            runtime.enqueue("import_replay", import_id=str(import_id), seq=0)
            logger.warning("import_continues_after_a_restart", import_id=str(import_id))
        for row in reversed(rows):
            said = {u.role: u.text for u in source_units(row)}
            runtime.enqueue("post_flight", batch_id=str(row.batch_id), prompt=said.get("user", ""), response=said.get("assistant", ""),
                            conversation_id=str(row.conversation_id), model_used="")
        if rows:
            logger.warning("unprocessed_exchanges_requeued", count=len(rows), more=len(rows) == AT_ONCE)
        return len(rows)
    finally:
        db.close()
