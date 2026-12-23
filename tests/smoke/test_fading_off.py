"""Fading is off by default (R3 step 3): no exchange loses strength, is archived, or leaves for cold storage."""
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.api.config import settings
from src.api.db import SessionLocal
from src.ingestion.importer import POLICIES, compute_decay
from src.memory.models import ColdStorage, Conversation, EpisodicMemory
from src.workers.decay import apply_decay

NOW = datetime.now(timezone.utc)
YEAR_AGO = NOW - timedelta(days=365)


def stored(db, conversation, **more):
    row = EpisodicMemory(id=uuid.uuid4(), conversation_id=conversation, batch_id=uuid.uuid4(), timestamp=YEAR_AGO,
                         raw_text="User: The gate code is 4417.\n\nAssistant: Noted.", topic_tags=[], intent_tags=[],
                         context_reliance="Zero_Shot", idempotency_key=str(uuid.uuid4()), **more)
    db.add(row)
    return row.id


@pytest.fixture
def conversation():
    with SessionLocal() as db:
        cid = uuid.uuid4()
        db.add(Conversation(id=cid))
        db.commit()
        yield db, cid
        db.rollback()
        db.query(EpisodicMemory).filter_by(conversation_id=cid).delete()
        db.query(Conversation).filter_by(id=cid).delete()
        db.commit()


def test_a_year_old_exchange_keeps_its_strength_and_a_faded_one_gets_it_back(conversation):
    db, cid = conversation
    fresh = stored(db, cid, decay_score=1.0)
    faded = stored(db, cid, decay_score=0.03, is_archived=True, access_count=4)
    db.commit()
    apply_decay(cycles=96)
    db.expire_all()
    for ident in (fresh, faded):
        row = db.get(EpisodicMemory, ident)
        assert row.decay_score == 1.0 and row.is_archived is False
        assert db.get(ColdStorage, ident) is None
    assert db.get(EpisodicMemory, faded).access_count == 4


def test_switched_on_it_fades_as_before(conversation, monkeypatch):
    db, cid = conversation
    monkeypatch.setattr(settings, "memory_fading_enabled", True)
    ident = stored(db, cid, decay_score=1.0)
    db.commit()
    apply_decay(cycles=16)
    db.expire_all()
    assert db.get(EpisodicMemory, ident).decay_score == pytest.approx(settings.decay_daily_unaccessed, abs=1e-6)


@pytest.mark.parametrize("policy", POLICIES)
def test_an_imported_old_chat_arrives_at_full_strength(policy):
    assert compute_decay(policy, YEAR_AGO, NOW, False) == (1.0, None, False)
