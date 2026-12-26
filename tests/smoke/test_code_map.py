"""The map of a project in several languages, in the database: which files are in it, where imports and calls lead, and that it follows the code. Run inside disposable_database.py (empty_replay_database)."""
import subprocess

import pytest

from src.coding import reconciler
from src.coding.code_graph import CodeExtractor, where_symbol_rows
from src.coding.languages import Places
from src.coding.project_facts import derive_project_facts
from src.memory.models import CodexEdge, CodexEntity, Project
from tests.smoke.test_facts_for_apps import app  # noqa: F401

FILES = {
    "package.json": '{"name": "root"}', ".gitignore": "made/\n",
    "packages/shared/package.json": '{"name": "@shop/shared", "exports": {"./sums": {"types": "./src/sums.ts"}, ".": "./src/index.ts"}}',
    "packages/shared/src/sums.ts": "export function total() {}\n", "packages/shared/src/index.ts": 'export * from "./sums";\n',
    "apps/web/package.json": '{"name": "web"}', "apps/web/tsconfig.json": '{ // short names\n "compilerOptions": {"paths": {"~/*": ["./src/*"]},} }',
    "apps/web/src/store.ts": 'export const save = () => {};\nexport const Save = () => {};\nexport function map() {}\n',
    "apps/web/src/page.tsx": 'import { save } from "~/store";\nimport { total } from "@shop/shared/sums";\nimport { total as again } from "@shop/shared";\nimport { map } from "library";\n'
                             "export function Page() { save(); total(); again(); map(); return <p>hi</p>; }\n",
    "made/big.ts": "export function made() {}\n", "node_modules/library/index.ts": "export function map() {}\n", ".copies/other.ts": "export function copied() {}\n",
    "go.mod": "module shop\n\ngo 1.23\n\nrequire (\n\tgithub.com/some/router v1.2.0\n\tgolang.org/x/text v0.9.0 // indirect\n)\n",
    "Cargo.toml": '[package]\nname = "shop"\n[dependencies]\nserde = "1"\ntokio = {version = "1.4"}\n',
    "tool.py": 'class Tool:\n    """   """\n\ndef tool():\n    pass\n',
}


@pytest.fixture
def shop(tmp_path):
    for name, text in FILES.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    return tmp_path


def test_where_an_import_leads(shop):
    places = Places(shop, [f for f in FILES if not f.startswith(("made", "node_modules", "."))])
    assert [places.find("apps/web/src/page.tsx", w) for w in ("~/store", "./store", "./store.js", "@shop/shared/sums", "@shop/shared", "library", "~/nothing")] == [
        *["apps/web/src/store.ts"] * 3, "packages/shared/src/sums.ts", "packages/shared/src/index.ts", None, None]


def test_the_map_of_a_project_in_two_languages(app, shop):
    db, _ = app
    project = Project(name="shop", slug="shop", roots=[str(shop)], settings={})
    db.add(project)
    db.commit()
    extractor = CodeExtractor(project)
    assert extractor.iter_files() == ["apps/web/src/page.tsx", "apps/web/src/store.ts", "packages/shared/src/index.ts", "packages/shared/src/sums.ts", "tool.py"]      # not what git ignores, libraries, hidden folders
    extractor.full_sync(db)

    def links():
        name = {e.id: e.properties["display_name"].rsplit("/", 1)[-1] for e in db.query(CodexEntity)}
        return {(name[e.source_id], e.relation, name[e.target_id], e.extraction_confidence) for e in db.query(CodexEdge)}
    first = links()
    assert first == {("page.tsx", "imports", "store.ts", 1.0), ("page.tsx", "imports", "sums.ts", 1.0), ("page.tsx", "imports", "index.ts", 1.0),
                     ("page.tsx:Page", "calls", "store.ts:save", 1.0), ("page.tsx:Page", "calls", "sums.ts:total", 1.0)}                                                  # `map` is the library's, not ours
    assert {r["name"] for r in where_symbol_rows(db, "save", project.id)} == {"apps/web/src/store.ts:save", "apps/web/src/store.ts:Save"}
    assert {r["name"] for r in where_symbol_rows(db, "tool", project.id)} >= {"tool.Tool", "tool.tool"}

    ids = {e.canonical_name: e.id for e in db.query(CodexEntity)}
    extractor.sync_files(db, extractor.iter_files())
    assert links() == first and {e.canonical_name: e.id for e in db.query(CodexEntity)} == ids             # again: nothing changes

    (shop / "apps/web/src/store.ts").write_text("export const put = () => {};\n")
    extractor.sync_files(db, ["apps/web/src/store.ts"])
    assert not where_symbol_rows(db, "save", project.id) and where_symbol_rows(db, "put", project.id)


def test_an_edit_not_yet_committed_is_found(app, shop):
    db, _ = app
    project = Project(name="shop", slug="shop", roots=[str(shop)], settings={})
    db.add(project)
    db.commit()
    (shop / "new.go").write_text("package shop\nfunc Fresh() {}\n")
    reconciler._freshen_cache.pop(project.id, None)
    reconciler.freshen_working_tree(db, project)
    assert [r["file"] for r in where_symbol_rows(db, "fresh", project.id)] == ["new.go"]


def test_what_go_and_rust_projects_depend_on(app, shop):
    db, _ = app
    project = Project(name="shop", slug="shop", roots=[str(shop)], settings={})
    db.add(project)
    db.commit()
    derive_project_facts(db, project)
    data = next(e.properties for e in db.query(CodexEntity).filter_by(project_id=project.id) if "dependencies" in e.canonical_name)
    assert data["data"]["go"] == {"declared": {"github.com/some/router": "v1.2.0"}} and data["data"]["rust"] == {"declared": {"serde": "1", "tokio": "1.4"}}
