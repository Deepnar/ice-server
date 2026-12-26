"""What a coding agent's hooks tell ICE by themselves: the person's message when it is given, the final answer when the agent stops.

An exchange is what the person wrote and what the agent said at the end; what its tools read or did in between is not sent. It is kept in a chat of its own
per session, in the project of the repository the agent works in. A repository ICE has not met becomes a project; elsewhere the session is an ordinary chat.
"""
import re
from collections import OrderedDict
from pathlib import Path
from typing import Optional

import structlog
from sqlalchemy.orm import Session

from src.memory.chat_ids import chat_uuid
from src.memory.models import Conversation
from src.services import chat_memory, projects

logger = structlog.get_logger("ice.agent_sessions")

MOST_WAITING = 500
_waiting: OrderedDict = OrderedDict()             # session -> messages with no answer yet: more than one when the person wrote again while it worked

# Claude Code puts its own notices where the person's messages go. They are marked by these tags, and are not something the person said.
_NOTICE = re.compile(r"<(task-notification|system-reminder)\b.*?</\1>", re.S)


def said(session: str, message: str) -> str:
    """The person wrote *message* in this session. Returns what of it is the person's."""
    words = _NOTICE.sub("", message).strip()
    if words:
        _waiting.setdefault(session, []).append(words)
        _waiting.move_to_end(session)
        while len(_waiting) > MOST_WAITING:
            left, _ = _waiting.popitem(last=False)
            logger.warning("agent_message_without_answer_dropped", session=left)
    return words


def answered(session: str) -> str:
    """What the person wrote since the last answer; empty when ICE did not see it (it was started in between, or it was only a notice)."""
    return "\n\n".join(_waiting.pop(session, []))


def forget_waiting() -> None:
    _waiting.clear()


def place(db: Session, session: str, repository: str) -> Optional[Conversation]:
    """The session's chat, made in its project when it is new. None when the person said that sessions of this project are not kept."""
    project = projects.of_repository(db, repository) if repository else None
    if project is not None and (project.settings or {}).get("keep_sessions") is False:
        return None
    conv = db.get(Conversation, chat_uuid(session))
    if conv is None:
        chat_memory.choose(db, session, project=str(project.id) if project else None)
        conv = db.get(Conversation, chat_uuid(session))
    return conv


def repository_of(header: str) -> str:
    """The main folder of a repository, from git's own folder as the hook sends it (`git rev-parse --git-common-dir`): one for all its worktrees."""
    folder = Path(header.strip())
    return str(folder.parent if folder.name == ".git" else folder) if header.strip() and folder.is_absolute() else ""
