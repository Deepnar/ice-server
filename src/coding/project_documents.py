"""A project's own documents: README, docs, rules for agents. ICE reads them so that what they say is found; it never changes them.

The file is what is right, so nothing is derived from it: no summary, no facts, nothing for the background model to do. Each file is cut at its headings into
passages, each with its place (file, heading, line) and a vector. When a file changes, only the passages whose words changed get a new vector; when it goes,
they go. Everything here can be thrown away and read again. They are searched only from the project they belong to (`_documents_leg` in the orchestrator).
"""
import hashlib
import itertools
import re
import stat
import time
from datetime import datetime, timezone
from pathlib import Path

import structlog
from sqlalchemy import text

from src.api.config import settings
from src.memory import pieces
from src.memory.models import ProjectPassage
from src.memory.pieces import LETTERS_PER_TOKEN
from src.workers.runtime import yield_if_user_active

logger = structlog.get_logger("ice.coding.project_documents")

READ = {".md", ".mdx", ".mdc", ".markdown", ".rst", ".adoc", ".asciidoc", ".org"}
PASSAGES_AT_ONCE = 300
_looked: dict = {}               # project id -> when, on this process's clock
_seen: dict = {}                 # project id -> {file: (changed, size)}, as last read by this process

_FENCE = re.compile(r"^\s{0,3}(`{3,}|~{3,}|-{4,}$|={4,}$)")
_HEADING = re.compile(r"^(#{1,6}|={1,6}|\*{1,6})\s+(\S.*?)\s*#*\s*$")
_UNDER = re.compile(r"^([=\-~^\"'`*+#])\1{2,}\s*$")


def _headings(lines: list, ending: str) -> dict:
    """{line number: (depth, words, first line of what follows)}. Markdown's `#`, AsciiDoc's `==`, Org's `*`, and a line underlined with signs."""
    mark = {".adoc": "=", ".asciidoc": "=", ".org": "*"}.get(ending, "#" if ending != ".rst" else "")
    found, fence, signs, at = {}, "", [], 0
    if ending not in (".rst", ".org") and lines and lines[0].strip() == "---":             # front matter is no heading
        at = next((n + 1 for n, line in enumerate(lines[1:], 1) if line.strip() == "---"), 0)
    while at < len(lines):
        line = lines[at]
        fenced = _FENCE.match(line)
        if fence:
            fence = "" if fenced and line.strip().startswith(fence) else fence
        elif fenced and (line.lstrip()[0] in "`~" or mark == "="):
            fence = fenced.group(1)
        elif mark and (m := _HEADING.match(line)) and m.group(1)[0] == mark:
            found[at] = (len(m.group(1)), m.group(2), at + 1)
        elif mark in ("#", "") and at + 1 < len(lines) and line.strip() and not line[0].isspace() and (m := _UNDER.match(lines[at + 1])) \
                and (mark == "" or m.group(1) in "=-") and (at == 0 or not lines[at - 1].strip()) and len(lines[at + 1].strip()) >= min(len(line.strip()), 3):
            if m.group(1) not in signs:
                signs.append(m.group(1))
            found[at] = (signs.index(m.group(1)) + 1 if mark == "" else "=-".index(m.group(1)) + 1, line.strip(), at + 2)
            at += 1
        at += 1
    return found


def _table_head(words: str, at: int) -> str:
    """The first two lines of the table that *at* is inside of; empty when it is not inside one, or at its beginning."""
    before = words[:at].split("\n")
    if words[at:at + 1] != "|" or before[-1].strip():
        return ""
    rows = list(itertools.takewhile(lambda row: row.lstrip().startswith("|"), reversed(before[:-1])))
    return "\n".join(rows[:-3:-1]) + "\n" if len(rows) > 1 else ""


def cut(body: str, ending: str = ".md", tokens: int | None = None) -> list[tuple[int, str, str]]:
    """[(line, headings above it, words)]. A new passage begins at a heading, unless both parts are small; a long part is split between its sentences or
    lines, and a table that is split keeps its first two lines in each part."""
    most = int((tokens or settings.project_passage_tokens) * LETTERS_PER_TOKEN)
    lines = body.splitlines()
    heads = _headings(lines, ending)
    parts, above, start, after = [], [], 0, 0

    def close(stop):
        while start < stop and not lines[stop - 1].strip():
            stop -= 1
        if "\n".join(lines[after:stop]).strip():                  # a heading with nothing under it lives on in the headings of the next
            begin = next(n for n in range(start, stop) if lines[n].strip())
            parts.append((begin + 1, " › ".join(w for _, w in above), "\n".join(lines[begin:stop])))
    for at, (depth, words, follows) in sorted(heads.items()):
        close(at)
        above = [(d, w) for d, w in above if d < depth] + [(depth, words)]
        start, after = at, follows
    close(len(lines))

    out = []
    for line, path, words in parts:
        before = out[-1] if out else None
        if before and len(words) + len(before[2]) <= most and min(len(words), len(before[2])) < most // 3 and path.split(" › ")[0] == before[1].split(" › ")[0]:
            out[-1] = (before[0], before[1], f"{before[2]}\n\n{words}")
        elif len(words) <= most:
            out.append((line, path, words))
        else:
            for a, b in pieces.cut(words, most / LETTERS_PER_TOKEN):
                out.append((line + words.count("\n", 0, a), path, _table_head(words, a) + words[a:b]))
    return out


def files(project) -> dict[str, tuple[Path, int, int]]:
    """{path in the project: (file, changed, size)} of its documents. A link is not followed: its target is read where it lies, or lies outside."""
    from src.coding.code_graph import CodeExtractor
    look, out = CodeExtractor(project), {}
    for root in look.roots:
        if not root.is_dir():
            continue
        real, inside = root.resolve(), {}
        for name in look._listed(root):
            path = Path(name)
            if path.suffix.lower() not in READ or name in out or set(path.parts[:-1]) & look.ignores:
                continue
            at = root / name
            if at.parent not in inside:
                inside[at.parent] = at.parent.resolve().is_relative_to(real)
            try:
                about = at.lstat()
            except OSError:                                    # listed by git, but deleted
                continue
            if not inside[at.parent] or not stat.S_ISREG(about.st_mode):
                continue
            if about.st_size > settings.project_document_max_kb * 1024:
                logger.warning("project_document_too_large", project=project.slug, kilobytes=about.st_size // 1024)
                continue
            out[name] = (at, about.st_mtime_ns, about.st_size)
    return out


def _changed(root: Path, names: list) -> dict:
    """When each file was last changed: its last commit, or its own date where it differs from what is committed."""
    from src.coding.reconciler import _git
    edited = set((_git(root, "-c", "core.quotepath=off", "diff", "--name-only", "HEAD", "--", *names, strip=False) or "").splitlines())
    dates, when = {}, None
    for line in (_git(root, "-c", "core.quotepath=off", "log", "--format=%x00%cI", "--name-only", "--", *names, strip=False) or "").splitlines():
        if line.startswith("\0"):
            when = datetime.fromisoformat(line[1:])
        elif line:
            dates.setdefault(line, when)
    return {name: dates.get(name) if name not in edited else None for name in names}


def sync(db, project, embedder=None, at_most: int | None = None) -> dict:
    """Make the passages match the files as they are now. Costs a look at the files' dates when nothing changed.
    *at_most*: while somebody waits, more new passages than this are left to the background, which reads a few files at a time and stands aside for a chat."""
    if not settings.project_documents_enabled or not project.roots or not Path(project.roots[0]).is_dir():
        return {}                                             # a folder that is away for now keeps what was read
    if at_most is not None and time.monotonic() - _looked.get(project.id, float("-inf")) < settings.reconcile_on_read_min_interval_seconds:
        return {}
    _looked[project.id] = time.monotonic()
    now = files(project)
    dates = {name: (changed, size) for name, (_, changed, size) in now.items()}
    if _seen.get(project.id) == dates:
        return {}
    lock = text("SELECT pg_advisory_xact_lock(hashtext(:key))"), {"key": f"documents:{project.id}"}
    db.execute(*lock)
    mine = ProjectPassage.project_id == project.id
    have = {(p.path, p.file_hash) for p in db.query(ProjectPassage.path, ProjectPassage.file_hash).filter(mine).distinct()}
    bodies = {name: at.read_bytes() for name, (at, _, _) in now.items() if at.is_file()}
    hashes = {name: hashlib.sha256(body).hexdigest() for name, body in bodies.items()}
    fresh = [name for name in bodies if (name, hashes[name]) not in have]
    gone = sorted({path for path, _ in have} - set(bodies))
    stats = {"files": len(bodies), "read": len(fresh), "gone": len(gone), "passages": 0, "new_vectors": 0}
    if not (fresh or gone):
        db.commit()
        _seen[project.id] = dates
        return {}
    parts = {name: cut(bodies[name].decode("utf-8", errors="replace").replace("\0", ""), Path(name).suffix.lower()) for name in fresh}
    key = {name: [hashlib.sha256(f"{name}\n{heading}\n{words}".encode()).hexdigest() for _, heading, words in parts[name]] for name in fresh}
    old = {h: v for h, v in db.query(ProjectPassage.text_hash, ProjectPassage.embedding).filter(mine, ProjectPassage.path.in_([*fresh, *gone]))} if have else {}
    new = sum(h not in old for name in fresh for h in key[name])
    if at_most is not None and new > at_most:
        db.commit()
        logger.info("project_documents_left_for_later", project=project.slug, new=new)
        return {"later": new}
    changed = _changed(Path(project.roots[0]), fresh) if fresh else {}
    if gone:
        db.query(ProjectPassage).filter(mine, ProjectPassage.path.in_(gone)).delete(synchronize_session=False)
    left = settings.project_passages_max - db.query(ProjectPassage).filter(mine, ProjectPassage.path.not_in(fresh)).count()
    group = []
    for name in fresh:
        if len(parts[name]) > left:
            logger.warning("project_documents_over_the_limit", project=project.slug, limit=settings.project_passages_max)
            break
        left -= len(parts[name])
        group.append(name)
        if name is not fresh[-1] and sum(len(parts[n]) for n in group) < PASSAGES_AT_ONCE:
            continue
        stats["new_vectors"] += _write(db, project.id, {n: list(zip(parts[n], key[n], strict=True)) for n in group}, hashes,
                                       {n: changed.get(n) or datetime.fromtimestamp(now[n][1] / 1e9, timezone.utc) for n in group}, old, embedder)
        stats["passages"] += sum(len(parts[n]) for n in group)
        db.commit()
        group = []
        if at_most is None and name is not fresh[-1]:
            yield_if_user_active("project_documents")          # what was read stays; the rest is read when the person is done
            db.execute(*lock)
    db.commit()
    _seen[project.id] = dates
    logger.info("project_documents_read", project=project.slug, **stats)
    return stats


def _write(db, project_id, parts: dict, hashes: dict, dates: dict, vectors: dict, embedder) -> int:
    """These files' passages in place of what was there; a passage whose words are known keeps its vector. Returns how many were new."""
    new = {k: f"{name}\n{heading}\n{words}" for name, those in parts.items() for (_, heading, words), k in those if k not in vectors}
    if new:
        if embedder is None:
            from src.memory.embedder import get_embedder
            embedder = get_embedder()
        made = embedder.encode(list(new.values()), batch_size=16, convert_to_tensor=False, show_progress_bar=False)
        vectors.update({k: list(map(float, v)) for k, v in zip(new, made, strict=True)})
    db.query(ProjectPassage).filter(ProjectPassage.project_id == project_id, ProjectPassage.path.in_(list(parts))).delete(synchronize_session=False)
    db.add_all(ProjectPassage(project_id=project_id, path=name, place=n, line=line, heading=heading, text=words, file_hash=hashes[name], text_hash=k,
                              changed_at=dates[name], embedding=vectors[k])
               for name, those in parts.items() for n, ((line, heading, words), k) in enumerate(those))
    return len(new)


def shown(path: str, line: int, heading: str, changed_at, words: str) -> str:
    """A passage as the model reads it: where it stands, so that it can be opened, and how old it is."""
    return f"[From the project's file {path}, line {line}" + (f", under \"{heading}\"" if heading else "") + f"; last changed {changed_at:%Y-%m-%d}]\n{words}"


def search(db, project_id, words: str, vector, limit: int) -> list:
    """The nearest passages of this project by words and by meaning: [(row, {"words", "meaning"}, score)], best first."""
    key = {"p": project_id, "n": limit, "words": words, "vector": str([float(x) for x in vector])}
    take = "SELECT id, path, line, heading, text, changed_at FROM project_passages"
    by_words = db.execute(text(f"""{take}, LATERAL (SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS query
        FROM unnest(tsvector_to_array(to_tsvector('english', :words))) AS terms(lexeme)) q
        WHERE project_id = :p AND search_words @@ query ORDER BY ts_rank(search_words, query) DESC, id LIMIT :n"""), key).fetchall()
    by_meaning = db.execute(text(f"{take} WHERE project_id = :p ORDER BY embedding <=> CAST(:vector AS halfvec), id LIMIT :n"), key).fetchall()
    rows, found, score = {}, {}, {}
    for how, hits in (("words", by_words), ("meaning", by_meaning)):
        for place, row in enumerate(hits, 1):
            rows[row.id] = row
            found.setdefault(row.id, []).append(how)
            score[row.id] = score.get(row.id, 0) + 1 / (settings.retrieval_rrf_k + place)
    return [(rows[i], tuple(found[i]), score[i]) for i in sorted(score, key=lambda i: (-score[i], str(i)))][:limit]
