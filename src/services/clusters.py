"""Cluster service (E0): explicit cluster creation & turn assignment (C5)."""
import uuid
from datetime import datetime, timezone
from typing import List

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.memory.models import ContextCluster, EpisodicClusterLink, EpisodicMemory
from src.services.errors import NotFoundError


def list_subjects(db: Session, search: str = "", chat_id: str = "", limit: int = 50, offset: int = 0) -> dict:
    """The subjects inside each chat, as ICE sorted them: a name, its chat, how many exchanges. Largest first. Across chats: topics.py."""
    from src.services.errors import ValidationError
    params, where = {"limit": max(1, min(limit, 200)), "offset": max(0, offset)}, "NOT c.topic"
    if chat_id:
        try:
            params["chat"] = uuid.UUID(chat_id)
        except ValueError as exc:
            raise ValidationError("not a chat id") from exc
        where += " AND e.conversation_id = :chat"
    for n, word in enumerate(search.split()):
        where += f" AND strpos(lower(c.name), :w{n}) > 0"
        params[f"w{n}"] = word.lower()
    rows = db.execute(text(f"""
        SELECT c.id, c.name, v.id AS chat, v.title, count(*) AS n, count(*) OVER () AS total FROM context_clusters c
        JOIN episodic_cluster_links l ON l.cluster_id = c.id JOIN episodic_memory e ON e.id = l.episodic_id
        JOIN conversations v ON v.id = e.conversation_id AND v.memory_scope_type <> 'none' WHERE {where}
        GROUP BY c.id, c.name, v.id, v.title ORDER BY n DESC, c.name LIMIT :limit OFFSET :offset"""), params).all()
    return dict(total=rows[0].total if rows else 0,
                subjects=[dict(id=str(r.id), name=r.name, exchanges=r.n, chat=dict(id=str(r.chat), title=r.title)) for r in rows])


def create_cluster(db: Session, name: str, description: str = "") -> dict:
    cluster = ContextCluster(name=name, description=description, topic=True, named_by_person=True,
                             created_at=datetime.now(timezone.utc))
    db.add(cluster)
    db.commit()
    db.refresh(cluster)
    return {"id": str(cluster.id), "name": cluster.name}


def assign_turns(db: Session, cluster_id: str, turn_ids: List[str]) -> dict:
    cluster = db.query(ContextCluster).filter_by(id=uuid.UUID(cluster_id)).first()
    if not cluster:
        raise NotFoundError("Cluster not found")
    assigned = 0
    for tid in dict.fromkeys(turn_ids):
        turn = db.query(EpisodicMemory).filter_by(id=uuid.UUID(tid)).first()
        if turn:
            # C5's membership table drives clustering and retrieval. Keep the
            # legacy primary pointer for existing clients and cold archiving.
            if db.get(EpisodicClusterLink, (turn.id, cluster.id)) is None:
                db.add(EpisodicClusterLink(episodic_id=turn.id, cluster_id=cluster.id))
            turn.cluster_id = cluster.id
            assigned += 1
    db.commit()
    return {"assigned": assigned}
