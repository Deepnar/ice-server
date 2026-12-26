"""Reading code that is not Python for the code map: TypeScript, JavaScript, Go, Rust, Java, C, C++ and C#, with tree-sitter, the parser GitHub's own code navigation uses.

One reader for all; a language is one row of LANGUAGES: which parts of its grammar are things to find, which are calls, and what gives its name to the things
inside it. As for Python, only pointers are kept (name, place, signature, the first line of its comment), never the code itself. A file that does not parse in
one place is read in all others.
"""
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

MAX_BYTES = 2_000_000        # larger is made by a program, not written (T3 Code has files of 700,000 written by hand)
SIGNATURE_LENGTH = 300
FUNCTIONS = ("arrow_function", "function_expression", "generator_function")


@dataclass(frozen=True)
class Language:
    package: str                                       # tree_sitter_<package>
    things: dict                                       # part of the grammar -> kind
    calls: dict                                        # part of the grammar -> the field that says what is called
    holders: dict = field(default_factory=dict)        # not a thing itself, but its things carry its name: part -> field
    imports: str = ""                                  # the part that names another file
    grammar: str = "language"


_JS = {"function_declaration": "function", "generator_function_declaration": "function", "method_definition": "function", "class_declaration": "class", "variable_declarator": "", "field_definition": "", "assignment_expression": ""}
_TS = {**{k: v for k, v in _JS.items() if k != "field_definition"}, "public_field_definition": "", "abstract_class_declaration": "class", "interface_declaration": "interface",
       "type_alias_declaration": "type", "enum_declaration": "enum"}
_JS_CALLS = {"call_expression": "function", "new_expression": "constructor"}
_C = {"function_definition": "function", "struct_specifier": "class", "union_specifier": "class", "enum_specifier": "enum", "type_definition": "type", "preproc_function_def": "function"}
_C_CALLS = {"call_expression": "function"}

_TYPESCRIPT = Language("typescript", _TS, _JS_CALLS, imports="import_statement", grammar="language_typescript")
_TSX = Language("typescript", _TS, _JS_CALLS, imports="import_statement", grammar="language_tsx")
_JAVASCRIPT = Language("javascript", _JS, _JS_CALLS, imports="import_statement")
_CPP = Language("cpp", {**_C, "class_specifier": "class", "alias_declaration": "type"}, {**_C_CALLS, "new_expression": "type"}, imports="preproc_include")
_CSHARP = Language("c_sharp", {"class_declaration": "class", "struct_declaration": "class", "record_declaration": "class", "interface_declaration": "interface", "enum_declaration": "enum",
                               "method_declaration": "function", "constructor_declaration": "function", "local_function_statement": "function", "delegate_declaration": "type"},
                   {"invocation_expression": "function", "object_creation_expression": "type"})
_JAVA = Language("java", {"class_declaration": "class", "record_declaration": "class", "interface_declaration": "interface", "annotation_type_declaration": "interface", "enum_declaration": "enum",
                          "method_declaration": "function", "constructor_declaration": "function"},
                 {"method_invocation": "name", "object_creation_expression": "type"})
_GO = Language("go", {"function_declaration": "function", "method_declaration": "function", "type_spec": "type", "type_alias": "type", "const_spec": "constant", "var_spec": "constant"}, {"call_expression": "function"})
_RUST = Language("rust", {"function_item": "function", "function_signature_item": "function", "struct_item": "class", "union_item": "class", "enum_item": "enum", "trait_item": "interface", "type_item": "type",
                          "const_item": "constant", "static_item": "constant", "macro_definition": "function"}, {"call_expression": "function"}, holders={"impl_item": "type"})

LANGUAGES = {**dict.fromkeys((".ts", ".mts", ".cts"), _TYPESCRIPT), ".tsx": _TSX, **dict.fromkeys((".js", ".jsx", ".mjs", ".cjs"), _JAVASCRIPT), ".go": _GO, ".rs": _RUST, ".java": _JAVA,
             ".c": Language("c", _C, _C_CALLS, imports="preproc_include"), **dict.fromkeys((".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"), _CPP), ".cs": _CSHARP}


@lru_cache
def _reader(language_id: str):
    """Parser and query of a language, made once. The query finds things, holders, calls and imports in one pass, in C."""
    import importlib

    import tree_sitter
    language = next(v for v in LANGUAGES.values() if f"{v.package}.{v.grammar}" == language_id)
    grammar = tree_sitter.Language(getattr(importlib.import_module(f"tree_sitter_{language.package}"), language.grammar)())
    parts = [f"({p}) @thing" for p in {**language.things, **language.holders}] + [f"({p}) @call" for p in language.calls] + ([f"({language.imports}) @import"] if language.imports else [])
    return tree_sitter.Parser(grammar), tree_sitter.Query(grammar, "\n".join(parts)), tree_sitter


def _text(node) -> str:
    return node.text.decode("utf-8", "replace") if node is not None else ""


def _named(node):
    """The node that holds a thing's name. In C it sits inside the declarator, behind pointers and brackets."""
    found = node.child_by_field_name("left" if node.type == "assignment_expression" else "name")
    inner = node.child_by_field_name("declarator") if found is None else None
    while inner is not None:
        found, inner = inner, inner.child_by_field_name("declarator") or next((c for c in inner.named_children if inner.type in ("reference_declarator", "parenthesized_declarator")), None)
    return found


def _plain(name: str) -> str:
    """`a::b`, `a->b`, `a?.b` and `a<T>.b` as `a.b`; "" for anything that is not a chain of names."""
    name = re.sub(r"<[^<>]*>", "", re.sub(r"<[^<>]*>", "", name))
    name = re.sub(r"\s*(\?\.|::|->|\.)\s*", ".", name.strip().rstrip("!"))
    name = re.sub(r"^(this|Self|self)\.", "self.", name).replace("#", "")
    name = re.sub(r"^(module\.)?exports\.|\bprototype\.", "", name)
    return name if re.fullmatch(r"[\w$~]+(\.[\w$~]+)*", name) else ""


def _makes_function(value) -> bool:
    """`const save = () => …`, and a function handed to another that returns it: `memo(() => …)`, `Effect.fn("save")(function* () …)`."""
    if value is None:
        return False
    if value.type in FUNCTIONS:
        return True
    given = value.child_by_field_name("arguments") if value.type == "call_expression" else None
    return given is not None and any(c.type in FUNCTIONS for c in given.named_children)


def _at_top(node) -> bool:
    while node.parent is not None and node.parent.type in ("lexical_declaration", "variable_declaration", "export_statement", "const_declaration", "var_declaration", "var_spec_list", "ambient_declaration"):
        node = node.parent
    return node.parent is None or node.parent.parent is None


def _kind(language: Language, node) -> str:
    """What a node is, or "" when it is nothing to find: a local variable, or a type only mentioned."""
    kind = language.things.get(node.type, "")
    if node.type in ("variable_declarator", "public_field_definition", "field_definition"):
        value = node.child_by_field_name("value")
        if value is not None and value.type in FUNCTIONS or _at_top(node) and _makes_function(value):
            return "function"
        return "constant" if node.type == "variable_declarator" and _at_top(node) else ""
    if node.type == "assignment_expression":            # exports.save = function …
        return "function" if node.child_by_field_name("right").type in FUNCTIONS and node.child_by_field_name("left").type == "member_expression" else ""
    if kind == "constant" and language.package == "go":
        return kind if _at_top(node) else ""
    if node.type in ("struct_specifier", "union_specifier", "enum_specifier", "class_specifier") and node.child_by_field_name("body") is None:
        return ""
    if node.type == "type_spec":
        return {"struct_type": "class", "interface_type": "interface"}.get(getattr(node.child_by_field_name("type"), "type", ""), "type")
    return kind


def _whole(node):
    """The thing with what stands around it: `export`, `const`, `template <…>`."""
    while node.parent is not None and node.parent.type in ("export_statement", "lexical_declaration", "variable_declaration", "template_declaration", "type_declaration", "const_declaration", "var_declaration", "ambient_declaration"):
        if node.parent.type.endswith("_declaration") and len(node.parent.named_children) > 1 and node.parent.type != "template_declaration":
            break
        node = node.parent
    return node


def _signature(whole, node, source: bytes) -> str:
    body = node.child_by_field_name("body")
    value = node.child_by_field_name("value") or node.child_by_field_name("right")
    if value is not None and body is None:
        while value is not None and value.type == "call_expression":
            value = next((c for c in value.child_by_field_name("arguments").named_children if c.type in FUNCTIONS), None) if value.child_by_field_name("arguments") else None
        body = value.child_by_field_name("body") if value is not None else None
    end = body.start_byte if body is not None else node.end_byte
    text = " ".join(source[whole.start_byte:end].decode("utf-8", "replace").split())
    text = re.sub(r"(\s*(=>|[{=;:]))+$", "", re.sub(r"^(export |default |declare )+", "", text))
    return text if len(text) <= SIGNATURE_LENGTH else text[:SIGNATURE_LENGTH] + "…"


def _comment(before) -> str:
    """The first line of the comment that ends right above."""
    first, line = None, None
    while before is not None and ("comment" in before.type or before.type in ("attribute_item", "decorator")):
        if "comment" in before.type:
            if line is not None and before.end_point[0] < line - 1 or first is not None and _text(before).startswith("//!"):
                break
            first = before
        line, before = before.start_point[0], before.prev_named_sibling
    for said in _text(first).splitlines():
        said = re.sub(r"^\s*(///?!?|//!|/\*[*!]?|\*/?|<summary>)\s*|\s*\*/\s*$|</?\w+>", "", said).strip(" /*")
        if said and not re.match(r"(eslint|oxlint|tslint|@ts-|biome|prettier|copyright|spdx|licen[sc]e|#?region)", said, re.I):
            return said[:SIGNATURE_LENGTH]
    return ""


def read(pf, source: bytes, language: Language, symbol) -> None:
    """Fill *pf* (a ParsedFile) with what is in *source*. *symbol* makes a ParsedSymbol."""
    parser, query, tree_sitter = _reader(f"{language.package}.{language.grammar}")
    root = parser.parse(source).root_node
    found = tree_sitter.QueryCursor(query).captures(root)
    top = next((c for c in root.named_children if "comment" in c.type or c.type not in ("hash_bang_line", "package_clause")), None)
    after = top.next_named_sibling if top is not None and "comment" in top.type else None      # a comment on the file, not on the first thing in it
    header = after is not None and (after.start_point[0] > top.end_point[0] + 1 or _text(top).startswith("//!") or re.search("comment|import|package|include|us(e|ing)_", after.type))
    pf.symbols.append(symbol("", "module", 1, source.count(b"\n") + 1, f"module {pf.module}", _comment(top) if header else ""))

    frames, seen = [], {}                               # frames: (end, name, is a function, what `self` is called there), the things around a place, outermost first
    events = [(n.start_byte, 0, -n.end_byte, n) for n in found.get("thing", [])] + [(n.start_byte, 1, -n.end_byte, n) for n in found.get("call", [])]
    for start, is_call, _, node in sorted(events, key=lambda e: e[:3]):
        while frames and frames[-1][0] <= start:
            frames.pop()
        if is_call:
            around = [i for i, f in enumerate(frames) if f[2]]
            if not around:
                continue
            said = _plain(_text(node.child_by_field_name(language.calls[node.type])))
            on = node.child_by_field_name("object") if node.type == "method_invocation" else None
            if on is not None:
                said = _plain(f"{_text(on)}.{said}")
            me = frames[around[-1]][3]
            if me and said.startswith(me + "."):
                said = "self" + said[len(me):]
            if said:
                pf.calls.append((".".join(f[1] for f in frames[:around[-1] + 1]), said))
            continue
        if node.type in language.holders:
            frames.append((node.end_byte, _plain(_text(node.child_by_field_name(language.holders[node.type]))) or "?", False, ""))
            continue
        kind, name = _kind(language, node), _plain(_text(_named(node)))
        if not kind or not name:
            continue
        me = ""
        if node.type == "method_declaration" and language.package == "go":           # func (s *Store) Save(): in Go a method stands beside its type
            owner = re.match(r"\(\s*(\w+)?\s*\*?\s*(\w+)", _text(node.child_by_field_name("receiver")))
            if owner:
                me, name = owner.group(1) or "", f"{owner.group(2)}.{name}"
        qualname, whole = ".".join([f[1] for f in frames] + [name]), _whole(node)
        frames.append((node.end_byte, name, kind == "function", me))
        made = symbol(qualname, kind, node.start_point[0] + 1, node.end_point[0] + (node.end_point[1] > 0), _signature(whole, node, source), _comment(whole.prev_named_sibling))
        at = seen.get(qualname)
        if at is None:
            seen[qualname] = len(pf.symbols)
            pf.symbols.append(made)
        elif kind != "type" and not (kind == "interface" and pf.symbols[at].kind != "type"):          # `const User = …; type User = …`: the one that runs
            pf.symbols[at] = made

    for node in found.get("import", []):
        if language.imports == "preproc_include":
            path = _text(node.child_by_field_name("path"))
            if path.startswith('"'):
                pf.import_modules.add(path.strip('"'))
            continue
        where = _text(node.child_by_field_name("source")).strip("'\"`")
        pf.import_modules.add(where)
        for part in _parts(node, ("import_specifier", "namespace_import", "import_clause")):
            if part.type == "import_specifier":
                name = _text(part.child_by_field_name("name"))
                pf.imported_names[_text(part.child_by_field_name("alias")) or name] = (where, name)
            else:
                names = [c for c in part.named_children if c.type == "identifier"]
                if names:
                    pf.imported_names[_text(names[0])] = (where, "" if part.type == "namespace_import" else "default")


def _parts(node, types):
    for child in node.named_children:
        if child.type in types:
            yield child
        yield from _parts(child, types)


class Places:
    """Where an import leads, inside the project: a file beside it, another package of the same project (`package.json`), a short name (`tsconfig.json`)."""

    def __init__(self, root: Path, files: list):
        self.root, self.files = root, set(files)
        self.packages, self.short = {}, {}
        for file in files:
            if file.rsplit("/", 1)[-1] == "package.json":
                known = self._json(file)
                if known.get("name"):
                    self.packages[known["name"]] = (str(Path(file).parent), known.get("exports") or {})
            elif re.search(r"(^|/)[jt]sconfig[^/]*\.json$", file):
                options = self._json(file).get("compilerOptions") or {}
                base = Path(file).parent / (options.get("baseUrl") or ".")
                for short, targets in (options.get("paths") or {}).items():
                    if targets and isinstance(targets, list):
                        self.short.setdefault(str(Path(file).parent), []).append((short.rstrip("*"), str(base / targets[0].rstrip("*"))))

    def _json(self, file: str) -> dict:
        try:
            text = (self.root / file).read_text(encoding="utf-8", errors="replace")
            text = re.sub(r'("(?:\\.|[^"\\])*")|//[^\n]*|/\*.*?\*/', lambda m: m.group(1) or "", text, flags=re.S)        # these files may hold comments
            known = json.loads(re.sub(r",(\s*[}\]])", r"\1", text))
            return known if isinstance(known, dict) else {}
        except (OSError, ValueError):
            return {}

    def _file(self, path: str) -> str | None:
        import posixpath
        path = posixpath.normpath(path)
        bare = re.sub(r"\.[cm]?jsx?$", "", path)
        for tried in (path, *(bare + e for e in (".ts", ".tsx", ".mts", ".js", ".jsx", ".mjs", ".d.ts")), *(f"{path}/index{e}" for e in (".ts", ".tsx", ".js", ".jsx"))):
            if tried in self.files and Path(tried).suffix in LANGUAGES:
                return tried
        return None

    def find(self, file: str, where: str) -> str | None:
        """The project's file that *where*, written in *file*, means; None when it is not of this project."""
        folder = str(Path(file).parent)
        if where.startswith(".") or Path(file).suffix in (".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx"):
            return self._file(f"{folder}/{where}") or (None if where.startswith(".") else self._file(where) or self._file(f"include/{where}"))
        for at in [folder, *map(str, Path(folder).parents)]:
            for short, target in self.short.get(at, []):
                if short and where.startswith(short):
                    found = self._file(f"{target}/{where[len(short):]}")
                    if found:
                        return found
        name = "/".join(where.split("/")[:2 if where.startswith("@") else 1])
        if name not in self.packages:
            return None
        at, exports = self.packages[name]
        inside = where[len(name):].strip("/")
        given = exports.get(f"./{inside}" if inside else ".", None) if isinstance(exports, dict) else exports
        while isinstance(given, dict):
            given = next(iter(given.values()), None)
        return next((f for f in (self._file(f"{at}/{p}") for p in ([given] if isinstance(given, str) else []) + [f"src/{inside or 'index'}", inside or "index"]) if f), None)
