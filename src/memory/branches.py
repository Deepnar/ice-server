"""One chat, several versions of it; and a new chat that begins with an old one.

A message that is edited, or answered again, starts a version: a conversation of its own that begins with what was said before that message (`branch_of`,
`branch_until`) and belongs to the same chat (`version_of`). What came before is kept once and read by all of them. A new chat made from a chat is the
same without `version_of`: from there on the two are separate chats.

A version's own line is what was said in it and before it. What was said in another version of the same chat is not used in it, in no form: not the
exchange, not a fact from it, and not that a fact was replaced or called untrue there. Every other chat uses the version last written in. Nothing is
marked in the store for this; it is worked out when a question comes, so going back to an older version and writing there is all it takes.
"""
import uuid
from dataclasses import dataclass, field

from sqlalchemy import and_, or_, text

from src.memory.models import Conversation, EpisodicMemory



def line(db, conversation_id) -> list:
    """[(conversation, until)], this one first and then what it begins with; until is None for all of it."""
    out, until, at = [], None, uuid.UUID(str(conversation_id))
    while at is not None and at not in {c for c, _ in out}:
        out.append((at, until))
        row = db.query(Conversation.branch_of, Conversation.branch_until).filter(Conversation.id == at).first()
        if row is None or row.branch_of is None or row.branch_until is None:
            break
        at, until = row.branch_of, min(until or row.branch_until, row.branch_until)
    return out


def said_in(db, conversation_id, table=EpisodicMemory):
    """The condition for exchanges on this chat's own line."""
    (own, _), *before = line(db, conversation_id)
    return or_(table.conversation_id == own, *(and_(table.conversation_id == c, table.timestamp <= until) for c, until in before))


def with_beginnings(db, ids) -> list[str]:
    """These conversations and what they begin with."""
    return list(dict.fromkeys(str(c) for i in ids for c, _ in line(db, i)))


def versions(db, ids) -> list:
    """These conversations and every other version of the same chats."""
    ids = [uuid.UUID(str(i)) for i in ids]
    if not ids:
        return []
    roots = {r.version_of or r.id for r in db.query(Conversation.id, Conversation.version_of).filter(Conversation.id.in_(ids))}
    found = [r.id for r in db.query(Conversation.id).filter(or_(Conversation.id.in_(roots), Conversation.version_of.in_(roots)))]
    return list(dict.fromkeys([*ids, *found]))


@dataclass(frozen=True)
class Tree:
    """The chats that have versions or begin with another: every conversation of them, their lines, and which was last written in."""
    rows: dict = field(default_factory=dict)         # id -> (branch_of, branch_until, version_of)
    last: dict = field(default_factory=dict)         # id -> when something was last said in it

    def line(self, conv) -> list:
        out, until = [], None
        while conv in self.rows and conv not in {c for c, _ in out}:
            out.append((conv, until))
            parent, at, _ = self.rows[conv]
            if parent is None or at is None:
                break
            conv, until = parent, min(until or at, at)
        return out

    def chat(self, conv):
        return (self.rows[conv][2] or conv) if conv in self.rows else conv

    def chats(self) -> dict:
        out = {}
        for conv in self.rows:
            out.setdefault(self.chat(conv), []).append(conv)
        return out

    def in_use(self, convs):
        """The one last written in; one in which nothing was said yet does not count."""
        said = [c for c in convs if c in self.last]
        return max(said, key=lambda c: (self.last[c], str(c))) if said else None


def tree(db, chat=None) -> Tree:
    """All of them, or only what one chat needs."""
    where, params = "", {}
    if chat is not None:
        where, params = "AND (b.id = ANY(CAST(:ids AS uuid[])))", {"ids": [str(i) for i in versions(db, [chat])]}
    rows = db.execute(text(f"""
        WITH RECURSIVE t AS (
            SELECT b.id, b.branch_of, b.branch_until, b.version_of FROM conversations b WHERE (b.branch_of IS NOT NULL OR b.version_of IS NOT NULL) {where}
            UNION SELECT p.id, p.branch_of, p.branch_until, p.version_of FROM conversations p JOIN t ON p.id IN (t.branch_of, t.version_of))
        SELECT t.*, greatest((SELECT max(e.timestamp) FROM episodic_memory e WHERE e.conversation_id = t.id),
                             (SELECT max(e.timestamp) FROM cold_storage e WHERE e.conversation_id = t.id)) AS last FROM t"""), params).fetchall()
    return Tree({r.id: (r.branch_of, r.branch_until, r.version_of) for r in rows}, {r.id: r.last for r in rows if r.last is not None})


@dataclass(frozen=True)
class Unheard:
    """What a chat must not use, because it was said in a version that is not on its line or not in use."""
    messages: list = field(default_factory=list)
    facts: list = field(default_factory=list)        # still true here: only such a message replaced them or called them untrue
    marks: list = field(default_factory=list)        # ICE's own "this is not true" marks that came from such a message


def unheard(db, conv=None, named=()) -> Unheard:
    """Seen from *conv* (or from no chat). *named*: chats picked by hand, whose picked version is the one that counts."""
    if db is None:
        return Unheard()
    all_ = tree(db)
    if not all_.rows:
        return Unheard()
    me, named, seen = uuid.UUID(str(conv)) if conv else None, {uuid.UUID(str(n)) for n in named}, {}
    for convs in all_.chats().values():
        open_ = [me] if me in convs else [c for c in convs if c in named] or [all_.in_use(convs)]
        for c in open_:
            for part, until in all_.line(c):
                seen[part] = None if until is None or (part in seen and seen[part] is None) else max(seen.get(part) or until, until)
    whole = [str(c) for c in all_.rows if c not in seen]
    cut = {str(c): until for c, until in seen.items() if until is not None}
    if not whole and not cut:
        return Unheard()
    ids = [str(i) for i in db.execute(text(" UNION ".join(f"""
        SELECT e.id FROM {table} e WHERE e.conversation_id = ANY(CAST(:whole AS uuid[])) UNION
        SELECT e.id FROM unnest(CAST(:cut AS uuid[]), CAST(:until AS timestamptz[])) AS k(conv, until) JOIN {table} e ON e.conversation_id = k.conv AND e.timestamp > k.until"""
        for table in ("episodic_memory", "cold_storage"))), {"whole": whole, "cut": list(cut), "until": list(cut.values())}).scalars()]
    return Unheard(ids, *_not_said_here(db, ids)) if ids else Unheard()


def _not_said_here(db, ids: list) -> tuple[list, list]:
    """(facts that only these messages ended, marks that only they made)."""
    unheard_facts = dict(db.execute(text("""
        SELECT f.id, f.superseded_by FROM codex_facts f JOIN codex_fact_sources s ON s.fact_id = f.id LEFT JOIN unnest(CAST(:ids AS uuid[])) AS i(id) ON i.id = s.episodic_id
        WHERE f.id IN (SELECT superseded_by FROM codex_facts WHERE superseded_by IS NOT NULL)       -- the ones that replaced another
        GROUP BY f.id HAVING count(*) = count(i.id)"""), {"ids": ids}).fetchall())
    facts, marks = set(), []
    if unheard_facts:
        for fact, by in db.execute(text("SELECT id, superseded_by FROM codex_facts WHERE superseded_by = ANY(CAST(:by AS uuid[]))"), {"by": [str(f) for f in unheard_facts]}):
            while by in unheard_facts:                # replaced there, and what replaced it was itself replaced: the first one said here decides
                by = unheard_facts[by]
            if by is None:
                facts.add(str(fact))
    for content in db.execute(text("SELECT item_content FROM review_queue WHERE item_type = 'said_not_true' AND status = 'applied' AND item_content->>'reply' = ANY(:ids)"), {"ids": ids}).scalars():
        facts.update(content.get("facts") or [])
        marks += content.get("marks") or []
    return sorted(facts), marks
