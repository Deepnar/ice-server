"""E1b — the code graph: what is where in a project's code, read from the code itself into the ONE
codex, namespaced (spec D2/D3). Python by its own `ast`, other languages by `languages.py`.

Entities are POINTERS, never bodies: canonical name
``"{project_slug}:{module}.{qualname}"`` (casefolded — the codex convention;
display name in properties), with ``file_path``, ``line_start/end``,
``signature``, and the docstring FIRST LINE only. ``source='static_analysis'``
rows are derived memory: decay-exempt, journal-free (NO CodexEvents — a
re-parse writing thousands of events would bury T-track's signal), excluded
from conversational retrieval unless the query's project matches, and
bulk-rebuild safe. ``aliases`` stay empty so conversational
``get_or_create_entity`` can never re-attach a chat mention to a code row.

Edges: ``imports`` (module → module, project-internal) and ``calls``
(function/method → callee), resolved best-effort statically — same-module
names, imported names, ``self.``-methods, ``module.attr`` on imported project
modules — and tagged via ``extraction_confidence`` (1.0 resolved / 0.6
heuristic; codex_edges has no properties column — spec rev 3). All static
edges share the deterministic per-project batch id (rev 5), which
``_scope_batch_ids`` adds to an attached project's scope. The read side renders
a project's derived entities as code-graph anchors (``_code_graph_anchors``).

A Python module is named as Python names it (``src.memory.facts``), any other file by its path (``src/store.ts``): its extension stays, since
``store.ts``, ``store.css`` and ``store.go`` are three files. Two names in one file that differ only in case (``button``, ``Button``) are both kept.
"""
import ast
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import structlog
from sqlalchemy import insert, text

from src.api.config import settings
from src.coding.languages import LANGUAGES, MAX_BYTES, Places, read

from src.memory.models import CodexEdge, CodexEntity

logger = structlog.get_logger("ice.coding.code_graph")

SOURCE_STATIC = "static_analysis"
# Spec §4: single-user laptop reality — bootstrap refuses to walk past this.
# Spec §4 default ignore set; per-project additions via projects.settings["ignore"].
DEFAULT_IGNORES = {
    ".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
    ".ruff_cache", ".pytest_cache", ".eggs", "dist", "build",
    "models", "data", "logs",
}
ALWAYS_IGNORED = {"node_modules", "__pycache__", "venv"}      # where git says what belongs to the project, only these
FILES_AT_ONCE = 400


def code_graph_batch_id(project_id) -> uuid.UUID:
    """The deterministic source_batch for a project's static edges — and the
    'code-graph allowance' _scope_batch_ids grants project-scoped queries."""
    return uuid.uuid5(uuid.NAMESPACE_URL, f"ice:code-graph:{project_id}")


def canonical_for(slug: str, module: str, qualname: str = "") -> str:
    base = f"{slug}:{module}" if not qualname else f"{slug}:{module}.{qualname}"
    return base.casefold()


@dataclass
class ParsedSymbol:
    qualname: str            # "" for the module itself; "Cls.method" for methods
    kind: str                # module | class | function
    line_start: int
    line_end: int
    signature: str
    doc_first_line: str


@dataclass
class ParsedFile:
    module: str              # dotted module path relative to its root
    rel_path: str            # path relative to the project root (display/pointer)
    symbols: list = field(default_factory=list)          # [ParsedSymbol]
    import_modules: set = field(default_factory=set)     # dotted module names imported
    imported_names: dict = field(default_factory=dict)   # local name -> "module.qualname" or "module"
    calls: list = field(default_factory=list)            # [(caller_qualname, callee_local_ref)]
    # Python: imported_names as above. Other languages: local name -> (what the import says, name there); import_modules as written.
    parse_error: Optional[str] = None


def _signature(node) -> str:
    """Compact def/class signature from the AST — no body text ever."""
    if isinstance(node, ast.ClassDef):
        bases = [ast.unparse(b) for b in node.bases]
        return f"class {node.name}({', '.join(bases)})" if bases else f"class {node.name}"
    try:
        args = ast.unparse(node.args)
    except Exception:
        args = "..."
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(node.returns)}" if getattr(node, "returns", None) else ""
    return f"{prefix} {node.name}({args}){ret}"


def _doc_first_line(node) -> str:
    doc = ast.get_docstring(node, clean=True)
    if not doc or not doc.strip():
        return ""
    return doc.strip().splitlines()[0].strip()


class _FileVisitor(ast.NodeVisitor):
    """One pass: symbols (classes/functions with pointers), imports, and raw
    call references attributed to the enclosing function/method."""

    def __init__(self, pf: ParsedFile):
        self.pf = pf
        self._stack: list = []   # enclosing (kind, name) frames

    def _qualname(self, name: str) -> str:
        return ".".join([n for _, n in self._stack] + [name])

    def _caller(self) -> Optional[str]:
        """Qualname of the innermost enclosing function/method (a call at
        module or class-body level has no caller entity)."""
        last_fn = None
        for i, (kind, _) in enumerate(self._stack):
            if kind == "function":
                last_fn = i
        if last_fn is None:
            return None
        return ".".join(name for _, name in self._stack[: last_fn + 1])

    def visit_ClassDef(self, node):
        q = self._qualname(node.name)
        self.pf.symbols.append(ParsedSymbol(
            q, "class", node.lineno, node.end_lineno or node.lineno,
            _signature(node), _doc_first_line(node)))
        self._stack.append(("class", node.name))
        self.generic_visit(node)
        self._stack.pop()

    def _visit_fn(self, node):
        q = self._qualname(node.name)
        self.pf.symbols.append(ParsedSymbol(
            q, "function", node.lineno, node.end_lineno or node.lineno,
            _signature(node), _doc_first_line(node)))
        self._stack.append(("function", node.name))
        self.generic_visit(node)
        self._stack.pop()

    visit_FunctionDef = _visit_fn
    visit_AsyncFunctionDef = _visit_fn

    def visit_Import(self, node):
        for alias in node.names:
            self.pf.import_modules.add(alias.name)
            self.pf.imported_names[alias.asname or alias.name.split(".")[0]] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node):
        if node.level:  # relative import → resolve against this module's package
            pkg_parts = self.pf.module.split(".")[: -node.level] if node.level <= len(
                self.pf.module.split(".")) else []
            base = ".".join(pkg_parts + ([node.module] if node.module else []))
        else:
            base = node.module or ""
        if base:
            self.pf.import_modules.add(base)
            for alias in node.names:
                if alias.name != "*":
                    self.pf.imported_names[alias.asname or alias.name] = f"{base}.{alias.name}"
        self.generic_visit(node)

    @staticmethod
    def _dotted(f) -> Optional[str]:
        """A pure Name/Attribute chain as a dotted string; None otherwise."""
        parts = []
        while isinstance(f, ast.Attribute):
            parts.append(f.attr)
            f = f.value
        if isinstance(f, ast.Name):
            parts.append(f.id)
            return ".".join(reversed(parts))
        return None

    def visit_Call(self, node):
        caller = self._caller()
        if caller is not None:
            ref = self._dotted(node.func)
            if ref:
                self.pf.calls.append((caller, ref))
        self.generic_visit(node)


class CodeExtractor:
    """Full + incremental parse for one project."""

    def __init__(self, project):
        self.project = project
        self.slug = project.slug
        self.roots = [Path(r) for r in (project.roots or [])]
        extra = set((project.settings or {}).get("ignore", []))
        self.ignores = DEFAULT_IGNORES | extra
        self.batch_id = code_graph_batch_id(project.id)
        self._places: Optional[Places] = None

    # ── Discovery / parsing ─────────────────────────────────────────────

    def _root_for(self, rel_path: str) -> Optional[Path]:
        for root in self.roots:
            if (root / rel_path).exists():
                return root
        return self.roots[0] if self.roots else None

    def reads(self, rel_path: str) -> bool:
        """Whether this file belongs in the map: in a language it reads, and not in a folder of other people's or made code."""
        path = Path(rel_path)
        return (path.suffix == ".py" or path.suffix in LANGUAGES) and not any(p in self.ignores or p.startswith(".") for p in path.parts[:-1])

    def _listed(self, root: Path) -> list:
        """Every file of the project under *root*. In a git repository git says which: what .gitignore leaves out is not the project's."""
        from src.coding.reconciler import _git
        listed = _git(root, "-c", "core.quotepath=off", "ls-files", "-co", "--exclude-standard", strip=False)
        if listed is not None:
            self.ignores -= DEFAULT_IGNORES - ALWAYS_IGNORED - set((self.project.settings or {}).get("ignore", []))
            return sorted(set(filter(None, listed.splitlines())))
        return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())

    def iter_files(self) -> list:
        """Relative paths of the code across all roots, ignore-filtered, capped."""
        out = []
        for root in self.roots:
            if not root.is_dir():
                continue
            out += [f for f in self._listed(root) if self.reads(f)]
        if len(out) > settings.code_graph_max_files:
            logger.warning("code_graph_file_cap", files=len(out), cap=settings.code_graph_max_files, project=self.slug)
        return out[:settings.code_graph_max_files]

    def places(self) -> Places:
        if self._places is None:
            root = self.roots[0]
            self._places = Places(root, [f for f in self._listed(root) if not any(p in self.ignores or p.startswith(".") for p in Path(f).parts[:-1])])
        return self._places

    def module_name(self, rel_path: str) -> str:
        if not rel_path.endswith(".py"):
            return rel_path
        parts = list(Path(rel_path).parts)
        parts[-1] = parts[-1][:-3]  # strip .py
        if parts[-1] == "__init__":
            parts = parts[:-1] or ["__init__"]
        return ".".join(parts)

    def parse_file(self, rel_path: str) -> Optional[ParsedFile]:
        """Parse the working tree as-is (the map must match what the agent
        sees). Returns None when the file is gone (treated as a deletion by
        sync); a Python syntax error returns a ParsedFile with parse_error set."""
        root = self._root_for(rel_path)
        path = root / rel_path if root else None
        if path is None or not path.is_file() or not self.reads(rel_path):
            return None
        pf = ParsedFile(module=self.module_name(rel_path), rel_path=rel_path)
        if path.suffix != ".py":
            source = path.read_bytes()
            if len(source) > MAX_BYTES:
                logger.info("code_graph_file_too_large", file=rel_path, bytes=len(source), project=self.slug)
                return None
            read(pf, source, LANGUAGES[path.suffix], ParsedSymbol)
            return pf
        source = path.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(source)
        except SyntaxError as exc:
            pf.parse_error = f"line {exc.lineno}: {exc.msg}"
            return pf
        pf.symbols.append(ParsedSymbol(
            "", "module", 1, len(source.splitlines()) or 1,
            f"module {pf.module}", _doc_first_line(tree)))
        _FileVisitor(pf).visit(tree)
        return pf

    # ── Sync (delete-and-recreate with canonical-stable updates) ─────────

    def _file_entities(self, db, rel_paths: list) -> dict:
        """What the map holds for these files: path -> canonical name -> entity."""
        out: dict = {f: {} for f in rel_paths}
        for e in db.query(CodexEntity).filter(CodexEntity.project_id == self.project.id, CodexEntity.source == SOURCE_STATIC,
                                              CodexEntity.properties["file_path"].astext.in_(rel_paths)):
            out[e.properties["file_path"]][e.canonical_name] = e
        return out

    def _entity_payload(self, sym: ParsedSymbol, rel_path: str) -> str:
        doc = f" — {sym.doc_first_line}" if sym.doc_first_line else ""
        return f"{sym.signature}{doc}  ({rel_path}:{sym.line_start})"

    def _upsert_symbol(self, db, pf: ParsedFile, sym: ParsedSymbol, existing: dict, stats: dict, known: dict, taken: dict) -> CodexEntity:
        """*known*: canonical name -> id of everything in the project's map. *taken*: the names of this file so far."""
        python = pf.rel_path.endswith(".py")
        display = (f"{pf.module}{'.' if python else ':'}{sym.qualname}" if sym.qualname else pf.module)
        module, n = pf.module, 1
        while taken.setdefault(canonical_for(self.slug, module, sym.qualname), sym.qualname) != sym.qualname:
            n += 1                                      # another name here is the same but for its case
            module = f"{pf.module}~{n}"
        canonical = canonical_for(self.slug, module, sym.qualname)
        values = dict(
            entity_type=sym.kind, context_payload=self._entity_payload(sym, pf.rel_path), project_id=self.project.id, source=SOURCE_STATIC,
            properties={"display_name": display, "kind": sym.kind, "file_path": pf.rel_path, "line_start": sym.line_start, "line_end": sym.line_end,
                        "signature": sym.signature, "docstring_summary": sym.doc_first_line, "project_slug": self.slug})
        ent = existing.pop(canonical, None)
        if ent is None and canonical in known:
            # Known under another file path (the file moved), or a second time in this file: the name stays unique.
            ent = db.get(CodexEntity, known[canonical])
        if ent is None:
            ent = CodexEntity(id=uuid.uuid5(uuid.NAMESPACE_URL, f"ice:code:{canonical}"), canonical_name=canonical, aliases=[], tags=[], description="",
                              embedding=None,             # rev 9: code entities skip embeddings
                              last_updated=datetime.now(timezone.utc), **values)
            db.add(ent)
            known[canonical] = ent.id
            stats["created"] += 1
        else:
            for name, value in values.items():
                if getattr(ent, name) != value:
                    setattr(ent, name, value)
                    ent.last_updated = datetime.now(timezone.utc)
            stats["updated"] += 1
        return ent

    def _delete_entities(self, db, entities, stats: dict, known: dict) -> None:
        entities = list(entities)
        if not entities:
            return
        ids = [e.id for e in entities]
        db.query(CodexEdge).filter(CodexEdge.source_id.in_(ids) | CodexEdge.target_id.in_(ids)).delete(synchronize_session=False)
        for ent in entities:
            known.pop(ent.canonical_name, None)
            db.delete(ent)
        stats["deleted"] += len(entities)

    def sync_files(self, db, rel_paths: list) -> dict:
        """Incremental delete-and-recreate for the given files (spec D5 step 1):
        vanished symbols (and vanished files) are hard-deleted with their
        edges — derived memory is regenerable, not history; surviving
        canonicals update in place so ids (and inbound cross-file edges)
        stay stable. Entities flush BEFORE edges (FK ordering)."""
        stats = {"files": 0, "created": 0, "updated": 0, "deleted": 0,
                 "edges": 0, "resolved": 0, "heuristic": 0, "parse_errors": 0}
        # E11 D4: at most one reparse of a project at a time, cross-process
        # (app + ice-mcp) — a read-freshen racing a commit-reconcile would
        # collide on the deterministic entity ids. Every writer path (freshen,
        # incremental reconcile, bootstrap full_sync) funnels through here;
        # the xact lock releases at this method's commit.
        db.execute(text("SELECT pg_advisory_xact_lock(hashtext(:pid))"),
                   {"pid": str(self.project.id)})
        parsed: list = []
        known = dict(db.query(CodexEntity.canonical_name, CodexEntity.id).filter(CodexEntity.project_id == self.project.id, CodexEntity.source == SOURCE_STATIC).all())
        rel_paths = list(dict.fromkeys(rel_paths))
        for start in range(0, len(rel_paths), FILES_AT_ONCE):
            some = rel_paths[start:start + FILES_AT_ONCE]
            here = self._file_entities(db, some)
            for rel in some:
                self._sync_file(db, rel, here[rel], known, parsed, stats)
            db.flush()   # entities BEFORE edges — no relationship() to order FKs
            if len(rel_paths) > FILES_AT_ONCE:
                for held in [o for o in db.identity_map.values() if isinstance(o, CodexEntity)]:
                    db.expunge(held)                    # a large project does not have to be in memory all at once
        self._rebuild_edges(db, parsed, known, stats)
        db.commit()
        logger.info("code_graph_sync", project=self.slug, **stats)
        return stats

    def _sync_file(self, db, rel: str, existing: dict, known: dict, parsed: list, stats: dict) -> None:
        pf, taken = self.parse_file(rel), {}
        if pf is None:                                  # file deleted
            return self._delete_entities(db, existing.values(), stats, known)
        stats["files"] += 1
        if pf.parse_error:
            # Rev 12: keep the last good map (a broken working tree is
            # usually mid-edit); mark the module unit as the parse_error
            # pointer. No symbol deletions, no edge rebuild.
            stats["parse_errors"] += 1
            ent = existing.get(canonical_for(self.slug, pf.module))
            if ent is None:
                ent = self._upsert_symbol(db, pf, ParsedSymbol("", "module", 1, 1, f"module {pf.module}", ""), {}, stats, known, taken)
            ent.properties = {**(ent.properties or {}), "parse_error": pf.parse_error}
            ent.last_updated = datetime.now(timezone.utc)
            logger.warning("code_graph_parse_error", file=rel, error=pf.parse_error, project=self.slug)
            return None
        ids = {sym.qualname: self._upsert_symbol(db, pf, sym, existing, stats, known, taken).id for sym in pf.symbols}
        # leftovers under this file = symbols that vanished from it
        self._delete_entities(db, existing.values(), stats, known)
        parsed.append((pf, ids))
        return None

    def full_sync(self, db) -> dict:
        """Bootstrap / force-push fallback: sync every discoverable file, then
        drop derived rows whose file no longer exists."""
        files = self.iter_files()
        live = set(files)
        stats = self.sync_files(db, files)
        stale = db.query(CodexEntity).filter(
            CodexEntity.project_id == self.project.id,
            CodexEntity.source == SOURCE_STATIC,
        ).all()
        gone = [e for e in stale
                if (e.properties or {}).get("file_path") not in live]
        if gone:
            self._delete_entities(db, gone, stats, {})
            db.commit()
        total = stats["resolved"] + stats["heuristic"]
        ratio = (stats["heuristic"] / total) if total else 0.0
        # Empirical deferral (spec rule 2b): heuristic >60% on ICE itself ⇒
        # tighten to imports-only. Logged, not enforced.
        logger.info("code_graph_bootstrap", project=self.slug,
                    heuristic_ratio=round(ratio, 3), **stats)
        return stats

    # ── Edge resolution ──────────────────────────────────────────────────

    def _resolve_call(self, pf: ParsedFile, ids: dict, caller: str, ref: str, known: dict, functions: dict):
        """Best-effort static resolution (spec D2 — no type inference).
        Returns (target id, confidence) or None. *functions*: a function's own name -> the ids that carry it."""
        sure = settings.code_graph_resolved_confidence
        python = pf.rel_path.endswith(".py")
        around = caller.split(".")
        # self.method() → the caller's class
        if ref.startswith("self."):
            for n in range(len(around) - 1, 0, -1):
                target = ids.get(".".join([*around[:n], ref[5:]])) or known.get(canonical_for(self.slug, pf.module, ".".join([*around[:n], ref[5:]])))
                if target is not None:
                    return target, sure
                if python:
                    break
            if python or "." in ref[5:]:
                return None
            ref = ref[5:]                               # the type may be in another file (Go, C++)
        else:
            # same-module qualname (foo, Cls.method); elsewhere than in Python also what stands beside the caller
            for n in range(0 if python else len(around), -1, -1):
                target = ids.get(".".join([*around[:n], ref]))
                if target is not None:
                    return target, sure
            head, _, attr = ref.rpartition(".")
            imported = pf.imported_names.get(head or ref)
            if not python and imported is not None:
                where, name = imported
                file = self.places().find(pf.rel_path, where)
                if file is None:
                    return None                         # from a library
                target = known.get(canonical_for(self.slug, file, attr if head and not name else ".".join(filter(None, [name, attr if head else ""]))))
                if target is not None:
                    return target, sure
                ref = attr if head and not name else name or ref       # handed on by an index file: by its name, below
                if head and name:
                    return None
            elif head:
                # imported prefix + attribute — alias map ("from a import C" /
                # "import a.b as c") or a full "import a.b" module path. Note
                # canonical_for(slug, "a.b", "c") == canonical_for(slug, "a.b.c"),
                # so a resolved prefix concatenates straight into the canonical.
                prefix = imported or (head if head in pf.import_modules else None)
                target = known.get(canonical_for(self.slug, f"{prefix}.{attr}")) if prefix and python else None
                return (target, sure) if target is not None else None
            elif imported:
                target = known.get(canonical_for(self.slug, imported))
                if target is not None:
                    return target, sure
        # heuristic: a unique function of that name anywhere in the project
        named = functions.get(ref.casefold(), ())
        return (named[0], settings.code_graph_heuristic_confidence) if len(named) == 1 else None

    def _rebuild_edges(self, db, parsed: list, known: dict, stats: dict) -> None:
        """The outgoing static edges of the parsed files, made anew."""
        if not parsed:
            return
        functions: dict = {}
        for canonical, fid in db.query(CodexEntity.canonical_name, CodexEntity.id).filter(
                CodexEntity.project_id == self.project.id, CodexEntity.source == SOURCE_STATIC, CodexEntity.entity_type == "function"):
            functions.setdefault(canonical.rsplit(".", 1)[-1], []).append(fid)
        now, rows = datetime.now(timezone.utc), []
        sources = [i for _, ids in parsed for i in ids.values()]
        for start in range(0, len(sources), 10_000):
            db.query(CodexEdge).filter(CodexEdge.source_id.in_(sources[start:start + 10_000]), CodexEdge.source == SOURCE_STATIC).delete(synchronize_session=False)
        for pf, ids in parsed:
            found: dict = {}
            for mod in sorted(pf.import_modules):
                file = mod if pf.rel_path.endswith(".py") else self.places().find(pf.rel_path, mod)
                target = known.get(canonical_for(self.slug, file)) if file else None
                if target is not None:
                    found.setdefault((ids[""], target, "imports"), settings.code_graph_resolved_confidence)
            for caller, ref in dict.fromkeys(pf.calls):
                resolved = self._resolve_call(pf, ids, caller, ref, known, functions) if caller in ids else None
                if resolved is not None:
                    found.setdefault((ids[caller], resolved[0], "calls"), resolved[1])
            for (src, tgt, relation), confidence in found.items():
                if src == tgt:
                    continue
                rows.append(dict(source_id=src, target_id=tgt, relation=relation, strength=1.0, source_batch=self.batch_id, confidence="active",
                                 extraction_confidence=confidence, negated=False, valid_from=now, source=SOURCE_STATIC))
                stats["edges"] += 1
                stats["resolved" if confidence >= settings.code_graph_resolved_confidence else "heuristic"] += 1
        for start in range(0, len(rows), 5_000):
            db.execute(insert(CodexEdge), rows[start:start + 5_000])


def where_symbol_rows(db, symbol: str, project_id=None) -> list:
    """ice_where's E1b engine: resolve a symbol against the code graph —
    exact canonical, then qualname-suffix match. Results carry project + path;
    an attached project's rows rank first (spec §4)."""
    sym = (symbol or "").strip().casefold()
    if not sym:
        return []
    like_escaped = sym.replace("%", r"\%").replace("_", r"\_")
    rows = db.execute(text("""
        SELECT id, canonical_name, entity_type, properties, project_id
        FROM codex_entities
        WHERE source = :src
          AND (canonical_name = :sym
               OR canonical_name LIKE :dot_suffix
               OR canonical_name LIKE :colon_suffix)
        ORDER BY length(canonical_name) ASC
        LIMIT 10
    """), {"src": SOURCE_STATIC, "sym": sym,
           "dot_suffix": f"%.{like_escaped}",
           "colon_suffix": f"%:{like_escaped}"}).fetchall()
    out = [
        {
            "canonical_name": r.canonical_name,
            "name": (r.properties or {}).get("display_name", r.canonical_name),
            "kind": (r.properties or {}).get("kind", r.entity_type),
            "project": (r.properties or {}).get("project_slug"),
            "file": (r.properties or {}).get("file_path"),
            "line_start": (r.properties or {}).get("line_start"),
            "line_end": (r.properties or {}).get("line_end"),
            "signature": (r.properties or {}).get("signature"),
            "doc": (r.properties or {}).get("docstring_summary"),
        }
        for r in rows
    ]
    if project_id is not None:
        pid = str(project_id)
        out.sort(key=lambda m: 0 if any(
            str(r.project_id) == pid and r.canonical_name == m["canonical_name"]
            for r in rows) else 1)
    return out
